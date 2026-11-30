#!/usr/bin/env python3
"""Generate denali0902 location-regression dataset (independent of core edits).

Pipeline (matches current Chrono + Mitsuba confocal code):
  - Fix SPAD + laser at car-roof origin
  - For each hidden-object center (x, y) on a 12×12 grid:
      * rewrite frame['bike']['pos'] = [x, y, z]
      * scan a FIXED 3×3 relay-wall patch centered near Y≈-8 (SPAD-visible)
      * call render_one_pixel() once per wall point → 9 × (128,) curves
      * stack in fixed (iy, ix) order → clean (3, 3, 128)
      * spawn 5 Poisson realizations (no Mitsuba re-render)

Layout::

  render_new/data/denali0902/
  ├── histograms/sample_XXXXXX.npy
  ├── labels.csv
  └── metadata.json

labels.csv columns:
  filename,x,y,requested_x,requested_y,position_id,noise_seed
where x,y are the *actual* bike.pos used for rendering (after NLOS clamp);
requested_* are the nominal 12×12 grid query. Train only on x,y.

Does not modify render_nlos_spad_grid / crossroads core; only imports helpers.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
CROSSROADS = ROOT.parent / "chrono-main" / "src" / "demos" / "vehicle" / "crossroads"
for p in (ROOT, CROSSROADS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import bike_model  # noqa: E402
import mitsuba as mi  # noqa: E402
import render_nlos_crossroads as rn  # noqa: E402
from render_nlos_ht_aggregate import focus_confocal_zup, transient_curve  # noqa: E402
from render_nlos_spad_grid import (  # noqa: E402
    BIN_WIDTH_OPL,
    DEFAULT_FOCUS_WALL,
    FOV_X_DEG,
    FOV_Y_DEG,
    NUM_BINS,
    OPL_SPAN_M,
    clamp_patch_to_wall,
    fov_patch_size,
    wall_face_x,
    wall_yz_bounds,
    zone_wall_points,
)
from render_nlos_three_pixels import render_one_pixel  # noqa: E402

# ---------------------------------------------------------------------------
# Grids / constants
# ---------------------------------------------------------------------------
X_POSITIONS = np.linspace(-3.0, 3.3, 12).tolist()
Y_POSITIONS = np.linspace(-18.0, -11.6, 12).tolist()
N_NOISE = 5
ZONES = 3
TEMPORAL_BINS = int(NUM_BINS)  # 128
DEFAULT_SPAD = [-7.5, -0.35, 2.4]
DEFAULT_BIKE_Z = 0.35
WALL_SW_NE = (-3.725, -3.725)
CLEAR_WALL_M = 0.05
FOCUS_WALL = [3.5, -8.0, 1.24]  # SPAD-visible relay patch center (fov layout)
PATCH_SCALE = 0.3

# Redesign-9 non-uniform layout (row-major → cube[iy, ix]):
#   row0: Y=-9.2 × Z={0.6,1.5,2.2}
#   row1: Y=-4.0 × Z={0.6,1.5,2.2}
#   row2: (Y=-2.5,Z=1.5), (Y=-2.5,Z=2.2), (Y=-1.0,Z=0.6)
REDESIGN9_WALLS = [
    [3.5, -9.2, 0.6],
    [3.5, -9.2, 1.5],
    [3.5, -9.2, 2.2],
    [3.5, -4.0, 0.6],
    [3.5, -4.0, 1.5],
    [3.5, -4.0, 2.2],
    [3.5, -2.5, 1.5],
    [3.5, -2.5, 2.2],
    [3.5, -1.0, 0.6],
]

# South-band 3×3: cluster near old W0, shift toward bike Y∈[-18,-11.6].
# Y cannot go much south of ≈-10.8 or SPAD→wall hits wall_sw.
# Drop far columns Y=-4 / -2.5 / -1. Low Z like W0 (not 2.2).
SOUTHBAND9_WALLS = [
    [3.5, -10.5, 0.50],
    [3.5, -10.5, 0.80],
    [3.5, -10.5, 1.15],
    [3.5, -9.85, 0.50],
    [3.5, -9.85, 0.80],
    [3.5, -9.85, 1.15],
    [3.5, -9.20, 0.50],
    [3.5, -9.20, 0.80],
    [3.5, -9.20, 1.15],
]


def bike_rel_aabb(static: dict, bike_template: dict) -> tuple[np.ndarray, np.ndarray]:
    parts = bike_model.get_bike_parts(static)
    corners = np.concatenate(
        [bike_model.part_world_corners(p, bike_template["pos"], bike_template.get("rot")) for p in parts],
        axis=0,
    )
    pos = np.asarray(bike_template["pos"], dtype=np.float64)
    return corners.min(0) - pos, corners.max(0) - pos


def resolve_spad_origin(
    static: dict,
    frame: dict,
    *,
    override: list[float] | None = None,
) -> list[float]:
    """SPAD world position: CLI override, else frame/scene (same rules as spad_grid)."""
    if override is not None:
        return [float(v) for v in override]
    nlos_cfg = {**rn.default_nlos_config(static), **static.get("nlos", {})}
    if frame.get("spad_origin"):
        return [float(x) for x in frame["spad_origin"]]
    frame_nlos = frame.get("nlos") or {}
    if frame_nlos.get("sensor_origin") and frame_nlos.get("sensor_mount") == "fixed":
        return [float(x) for x in frame_nlos["sensor_origin"]]
    rw = rn.resolve_relay_wall(
        {**nlos_cfg, "relay_wall_id": nlos_cfg.get("relay_wall_id", "wall_south_e")},
        static["static_boxes"],
    )
    return [float(x) for x in rn.resolve_device_origin(frame, nlos_cfg, rw["default_sensor_origin"])]


def los_y_at_x(x: float, spad_xy: np.ndarray) -> float:
    """LOS Y on the ray SPAD_XY → WALL_SW_NE corner, evaluated at wall-plane X."""
    spad_xy = np.asarray(spad_xy, dtype=np.float64).reshape(2)
    corner = np.asarray(WALL_SW_NE, dtype=np.float64)
    d = corner - spad_xy
    if abs(float(d[0])) < 1e-15:
        raise ValueError(f"degenerate LOS ray: spad_xy={spad_xy.tolist()} corner={corner.tolist()}")
    t = (float(x) - float(spad_xy[0])) / float(d[0])
    return float(spad_xy[1] + t * d[1])


def max_safe_y_for_x(
    x: float,
    rel_min: np.ndarray,
    rel_max: np.ndarray,
    spad_xy: np.ndarray,
) -> float:
    """Largest bike.pos Y such that full AABB stays in corner shadow and off the wall."""
    # Wall contact: x + rel_max[0] < 3.5 - CLEAR
    if float(x) + float(rel_max[0]) >= 3.5 - CLEAR_WALL_M:
        raise ValueError(f"x={x} too close to relay wall for this bike AABB")
    xmax = float(x) + float(rel_max[0])
    y_lim = los_y_at_x(xmax, spad_xy) - float(rel_max[1]) - 1e-3
    return y_lim


def assert_full_aabb_nlos(
    x: float,
    y: float,
    z: float,
    rel_min: np.ndarray,
    rel_max: np.ndarray,
    spad_xy: np.ndarray,
) -> None:
    mn = np.array([x, y, z], dtype=np.float64) + rel_min
    mx = np.array([x, y, z], dtype=np.float64) + rel_max
    if mx[0] >= 3.5 - CLEAR_WALL_M:
        raise ValueError(f"AABB touches relay wall at ({x},{y})")
    sw_xmax, sw_ymax = WALL_SW_NE
    if mn[0] < sw_xmax and mx[0] > -25.0 and mn[1] < sw_ymax and mx[1] > -25.0:
        raise ValueError(f"AABB intersects wall_sw at ({x},{y})")
    if mx[1] >= los_y_at_x(float(mx[0]), spad_xy) - 1e-6:
        raise ValueError(f"AABB has direct LOS at ({x},{y})")


def maybe_clamp_xy(
    x: float,
    y: float,
    rel_min: np.ndarray,
    rel_max: np.ndarray,
    spad_xy: np.ndarray,
    *,
    clamp_safe: bool,
) -> tuple[float, float, bool]:
    """Return (x,y,clamped). If clamp_safe, pull Y south enough for full-AABB NLOS."""
    try:
        assert_full_aabb_nlos(x, y, DEFAULT_BIKE_Z, rel_min, rel_max, spad_xy)
        return x, y, False
    except ValueError:
        if not clamp_safe:
            raise
        y2 = min(y, max_safe_y_for_x(x, rel_min, rel_max, spad_xy))
        assert_full_aabb_nlos(x, y2, DEFAULT_BIKE_Z, rel_min, rel_max, spad_xy)
        return x, y2, True


def segment_hits_wall_sw_xy(p0: np.ndarray, p1: np.ndarray) -> bool:
    sw_xmin, sw_xmax = -25.0, WALL_SW_NE[0]
    sw_ymin, sw_ymax = -25.0, WALL_SW_NE[1]
    x0, y0 = float(p0[0]), float(p0[1])
    x1, y1 = float(p1[0]), float(p1[1])
    dx, dy = x1 - x0, y1 - y0
    t0, t1 = 0.0, 1.0
    for p, q in (
        (-dx, x0 - sw_xmin),
        (dx, sw_xmax - x0),
        (-dy, y0 - sw_ymin),
        (dy, sw_ymax - y0),
    ):
        if abs(p) < 1e-15:
            if q < 0:
                return False
            continue
        r = q / p
        if p < 0:
            if r > t1:
                return False
            t0 = max(t0, r)
        else:
            if r < t0:
                return False
            t1 = min(t1, r)
    return t0 < t1 and t0 < 1.0 and t1 > 0.0


def _assert_spad_visible_grid(grid: np.ndarray, sensor_origin: list[float]) -> None:
    spad = np.asarray(sensor_origin, dtype=np.float64)
    zones = grid.shape[0]
    for iy in range(zones):
        for ix in range(zones):
            w = grid[iy, ix]
            if segment_hits_wall_sw_xy(spad, w):
                raise RuntimeError(
                    f"wall scan point grid[{iy},{ix}]={w.tolist()} is occluded from SPAD "
                    f"(behind SW corner)."
                )


def build_explicit_wall_grid(
    points_xyz: list[list[float]],
    sensor_origin: list[float],
    *,
    layout_name: str,
) -> tuple[np.ndarray, dict]:
    """Pack 9 wall XYZ into (3,3,3) row-major; verify SPAD visibility."""
    if len(points_xyz) != ZONES * ZONES:
        raise ValueError(f"expected {ZONES * ZONES} wall points, got {len(points_xyz)}")
    grid = np.zeros((ZONES, ZONES, 3), dtype=np.float64)
    for i, p in enumerate(points_xyz):
        iy, ix = divmod(i, ZONES)
        grid[iy, ix] = [float(p[0]), float(p[1]), float(p[2])]
    _assert_spad_visible_grid(grid, sensor_origin)
    ys = grid[:, :, 1].ravel()
    zs = grid[:, :, 2].ravel()
    meta = {
        "layout_name": layout_name,
        "face_x": float(grid[0, 0, 0]),
        "layout": (
            "explicit 9 points packed row-major into cube[iy,ix,:]; "
            "NOT a uniform Y×Z lattice"
        ),
        "y_span": [float(ys.min()), float(ys.max())],
        "z_span": [float(zs.min()), float(zs.max())],
        "points": {
            f"{iy}_{ix}": grid[iy, ix].tolist() for iy in range(ZONES) for ix in range(ZONES)
        },
        "points_flat_order": [grid[iy, ix].tolist() for iy in range(ZONES) for ix in range(ZONES)],
    }
    return grid, meta


def build_fixed_wall_grid(
    static: dict,
    sensor_origin: list[float],
    *,
    focus_wall: list[float],
    patch_scale: float,
    zones: int,
) -> tuple[np.ndarray, dict]:
    """Fixed 3×3 confocal points on SPAD-visible relay wall (Y≈-8)."""
    face_x = wall_face_x(static)
    y_min, y_max, z_min, z_max = wall_yz_bounds(static)
    cy, cz = float(focus_wall[1]), float(focus_wall[2])
    dist = math.sqrt(sum((float(focus_wall[i]) - float(sensor_origin[i])) ** 2 for i in range(3)))
    patch_w, patch_h = fov_patch_size(dist, scale=patch_scale)
    cy, cz, patch_w, patch_h = clamp_patch_to_wall(cy, cz, patch_w, patch_h, y_min, y_max, z_min, z_max)
    grid = zone_wall_points(face_x, cy, cz, patch_w, patch_h, zones_h=zones, zones_w=zones)
    _assert_spad_visible_grid(grid, sensor_origin)
    meta = {
        "layout_name": "fov_patch",
        "face_x": face_x,
        "center_yz": [cy, cz],
        "patch_w_h": [patch_w, patch_h],
        "spacing_yz": [patch_w / zones, patch_h / zones],
        "focus_wall": list(focus_wall),
        "patch_scale": patch_scale,
        "layout": "grid[iy, ix] = [face_x, Y(ix), Z(iy)]; iy=row(Z low→high), ix=col(Y low→high)",
        "points": {
            f"{iy}_{ix}": grid[iy, ix].tolist() for iy in range(zones) for ix in range(zones)
        },
    }
    return grid, meta


def resolve_time_axis(static: dict, frame: dict, nlos_cfg: dict) -> tuple[float, float, int, dict]:
    """Legacy shared OPL window → (start_opl, bin_width, bins, info)."""
    cfg = dict(nlos_cfg)
    cfg.update(
        scan_type="confocal",
        temporal_bins=TEMPORAL_BINS,
        bin_width_opl=float(BIN_WIDTH_OPL),
        fixed_temporal_bins=True,
        film_width=ZONES,
        film_height=ZONES,
    )
    lbo = rn.estimate_laser_bounce_opl(static, frame, cfg)
    start_opl, bins, info = rn.resolve_confocal_render_opl_window(static, frame, cfg, lbo)
    bins = int(TEMPORAL_BINS)
    # Keep legacy physical span 512×0.02 m; only bin count changes.
    bin_w = float(OPL_SPAN_M) / bins
    return float(start_opl), bin_w, bins, info


def confocal_target_rt(
    spad: np.ndarray,
    wall: np.ndarray,
    bike: np.ndarray,
) -> float:
    """Confocal hidden-object round-trip OPL: 2*(‖SPAD−W‖ + ‖W−bike‖)."""
    spad = np.asarray(spad, dtype=np.float64).reshape(3)
    wall = np.asarray(wall, dtype=np.float64).reshape(3)
    bike = np.asarray(bike, dtype=np.float64).reshape(3)
    return float(2.0 * (np.linalg.norm(spad - wall) + np.linalg.norm(wall - bike)))


def resolve_per_wall_opl_cprime(
    wall_grid: np.ndarray,
    sensor_origin: list[float],
    bike_xy_list: list[tuple[float, float]],
    bike_z: float,
    *,
    temporal_bins: int = TEMPORAL_BINS,
) -> dict:
    """Scheme C′: per-wall start=RT_min, shared bin_width ≈ max_span/(bins-1).

    Maps RT_min → bin 0 and RT_max → bin (bins-1) on the worst-case wall, so every
    theoretical target RT for the 144 poses falls in [0, bins).
    """
    spad = np.asarray(sensor_origin, dtype=np.float64).reshape(3)
    n_pos = len(bike_xy_list)
    rt = np.zeros((n_pos, ZONES, ZONES), dtype=np.float64)
    for pi, (bx, by) in enumerate(bike_xy_list):
        bike = np.array([float(bx), float(by), float(bike_z)], dtype=np.float64)
        for iy in range(ZONES):
            for ix in range(ZONES):
                rt[pi, iy, ix] = confocal_target_rt(spad, wall_grid[iy, ix], bike)

    rt_min = rt.min(axis=0)  # (3,3)
    rt_max = rt.max(axis=0)
    spans = rt_max - rt_min
    max_span = float(spans.max())
    if temporal_bins < 2:
        raise ValueError("temporal_bins must be >= 2 for C′")
    # Put RT_max at last valid bin index (bins-1), not past the window edge.
    bin_width = max_span / float(temporal_bins - 1)
    start_opl = rt_min.copy()  # (3,3)

    # Coverage: theo_bin in [0, bins)
    theo = (rt - start_opl[None, :, :]) / bin_width
    in_win = (theo >= 0.0) & (theo < float(temporal_bins))
    per_wall = []
    for iy in range(ZONES):
        for ix in range(ZONES):
            wi = iy * ZONES + ix
            cover = float(in_win[:, iy, ix].mean())
            per_wall.append(
                {
                    "wall_index": wi,
                    "iy": iy,
                    "ix": ix,
                    "wall_xyz": wall_grid[iy, ix].tolist(),
                    "RT_min": float(rt_min[iy, ix]),
                    "RT_max": float(rt_max[iy, ix]),
                    "span": float(spans[iy, ix]),
                    "start_opl": float(start_opl[iy, ix]),
                    "end_opl": float(start_opl[iy, ix] + temporal_bins * bin_width),
                    "coverage": cover,
                    "n_in": int(in_win[:, iy, ix].sum()),
                    "n_total": n_pos,
                    "theo_bin_min": float(theo[:, iy, ix].min()),
                    "theo_bin_max": float(theo[:, iy, ix].max()),
                }
            )

    return {
        "mode": "per_wall_cprime",
        "temporal_bins": int(temporal_bins),
        "bin_width_opl_m": float(bin_width),
        "physical_span_m": float(temporal_bins * bin_width),
        "max_wall_span_m": max_span,
        "start_opl_grid": start_opl,  # (3,3) ndarray
        "rt_min_grid": rt_min,
        "rt_max_grid": rt_max,
        "global_RT_min": float(rt.min()),
        "global_RT_max": float(rt.max()),
        "coverage_all": float(in_win.mean()),
        "n_paths_in": int(in_win.sum()),
        "n_paths_total": int(in_win.size),
        "per_wall": per_wall,
        "opl_of_bin_i": "start_opl[wall] + i * bin_width  (per-wall start)",
    }


def render_clean_cube(
    *,
    static: dict,
    frame: dict,
    mitsuba_cfg: dict,
    nlos_cfg: dict,
    wall_grid: np.ndarray,
    sensor_origin: list[float],
    start_opl: float | np.ndarray,
    bin_width: float,
    temporal_bins: int,
    spp: int,
    intensity_scale: float,
    material_mode: str = "retro",
) -> np.ndarray:
    """9× render_one_pixel → (3,3,128) clean intensity (scaled, no Poisson).

    ``start_opl`` may be a scalar (legacy shared window) or a (3,3) array (C′).
    ``material_mode``: prefer ``retro`` (strong retroreflective bike vs white diffuse wall);
    ``simple_diffuse`` was used for v1–v3 and makes bike≃wall (weak hidden return).
    """
    cube = np.zeros((ZONES, ZONES, temporal_bins), dtype=np.float32)
    start_grid: np.ndarray | None
    if np.ndim(start_opl) == 0:
        start_grid = None
        start_scalar = float(start_opl)
    else:
        start_grid = np.asarray(start_opl, dtype=np.float64).reshape(ZONES, ZONES)
        start_scalar = float(start_grid[0, 0])

    cfg = dict(nlos_cfg)
    cfg.update(
        scan_type="confocal",
        include_bike=True,
        include_car=False,
        temporal_bins=temporal_bins,
        start_opl=start_scalar,
        bin_width_opl=bin_width,
        fixed_temporal_bins=True,
        film_width=ZONES,
        film_height=ZONES,
        filter_bounces=-1,
    )
    rn.ensure_nlos_max_depth(mitsuba_cfg, cfg)

    for iy in range(ZONES):
        for ix in range(ZONES):
            wall_pt = wall_grid[iy, ix].tolist()
            s0 = float(start_grid[iy, ix]) if start_grid is not None else start_scalar
            cfg["start_opl"] = s0
            # Each call rebuilds the scene from `frame` (bike.pos) and re-aims laser.
            curve = render_one_pixel(
                static,
                frame,
                mitsuba_cfg,
                cfg,
                wall_pt,
                temporal_bins=temporal_bins,
                start_opl=s0,
                bin_width=bin_width,
                spp=spp,
                sensor_origin=sensor_origin,
                vest_only=False,
                material_mode=material_mode,
            )
            curve = np.asarray(curve, dtype=np.float32).reshape(-1)
            if curve.shape[0] < temporal_bins:
                pad = np.zeros(temporal_bins, dtype=np.float32)
                pad[: curve.shape[0]] = curve
                curve = pad
            cube[iy, ix] = curve[:temporal_bins]
    if intensity_scale != 1.0:
        cube *= np.float32(intensity_scale)
    return cube


def apply_poisson(clean: np.ndarray, seed: int) -> np.ndarray:
    """Poisson photon noise on already-scaled clean counts (no Mitsuba)."""
    rng = np.random.default_rng(seed)
    lam = np.clip(clean.astype(np.float64), 0.0, None)
    return rng.poisson(lam).astype(np.float32)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data" / "denali0902")
    ap.add_argument("--input", type=Path, default=ROOT)
    ap.add_argument("--base-frame", default="frames/frame_000000.json")
    ap.add_argument(
        "--spad-origin",
        nargs=3,
        type=float,
        default=None,
        help="Override SPAD world XYZ. Default: resolve from frame/scene JSON "
        f"(same rules as render_nlos_spad_grid; fallback hint {DEFAULT_SPAD}).",
    )
    ap.add_argument("--bike-z", type=float, default=DEFAULT_BIKE_Z)
    ap.add_argument("--grid-n", type=int, default=12, help="Positions along each of X and Y.")
    ap.add_argument("--x-min", type=float, default=X_POSITIONS[0])
    ap.add_argument("--x-max", type=float, default=X_POSITIONS[-1])
    ap.add_argument("--y-min", type=float, default=Y_POSITIONS[0])
    ap.add_argument("--y-max", type=float, default=Y_POSITIONS[-1])
    ap.add_argument("--focus-wall", nargs=3, type=float, default=FOCUS_WALL)
    ap.add_argument("--patch-scale", type=float, default=PATCH_SCALE)
    ap.add_argument(
        "--wall-layout",
        choices=("fov", "redesign9", "southband9"),
        default="fov",
        help="fov = original small patch near Y≈-8; redesign9 = large-baseline 9 pts; "
        "southband9 = 3×3 near W0 toward bike Y-band (no Y=-4/-2.5/-1).",
    )
    ap.add_argument(
        "--dataset-name",
        default=None,
        help="metadata.dataset name (default: out-dir folder name).",
    )
    ap.add_argument("--spp", type=int, default=2048)
    ap.add_argument(
        "--material-mode",
        choices=("retro", "simple_diffuse", "diffuse"),
        default="retro",
        help="Hidden-object BSDF. retro=strong retroreflective (≠ white diffuse wall); "
        "simple_diffuse=v1–v3 AABB diffuse (bike≃wall, weak NLOS).",
    )
    ap.add_argument("--variant", default="cuda_ad_rgb")
    ap.add_argument("--intensity-scale", type=float, default=1e6)
    ap.add_argument("--n-noise", type=int, default=N_NOISE)
    ap.add_argument("--limit", type=int, default=0, help="Only first N positions (0=all 144)")
    ap.add_argument("--start-id", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument(
        "--opl-mode",
        choices=("legacy", "per_wall_cprime"),
        default="legacy",
        help="legacy=shared start+0.08m bins; per_wall_cprime=per-wall RT_min start + "
        "bin_width=max_span/(bins-1)≈0.13m (scheme C′).",
    )
    ap.add_argument(
        "--preflight-opl",
        action="store_true",
        help="Only compute per-wall RT windows / coverage; no Mitsuba. Exits after report.",
    )
    ap.add_argument(
        "--preflight-one-sample",
        action="store_true",
        help="After OPL setup, render only the first job position (1 clean + n_noise), then exit.",
    )
    ap.add_argument("--skip-safety-check", action="store_true")
    ap.add_argument(
        "--clamp-safe",
        action="store_true",
        default=True,
        help="If a grid (x,y) breaks full-AABB NLOS, pull Y south to the safe max (default on).",
    )
    ap.add_argument("--no-clamp-safe", action="store_true", help="Fail on any unsafe grid point.")
    args = ap.parse_args()
    if args.no_clamp_safe:
        args.clamp_safe = False
    if int(args.grid_n) < 2:
        raise ValueError("--grid-n must be >= 2")
    x_positions = np.linspace(float(args.x_min), float(args.x_max), int(args.grid_n)).tolist()
    y_positions = np.linspace(float(args.y_min), float(args.y_max), int(args.grid_n)).tolist()
    print(
        f"[grid] {len(x_positions)}×{len(y_positions)}  "
        f"X=[{x_positions[0]:.3f},{x_positions[-1]:.3f}] span={x_positions[-1]-x_positions[0]:.3f} "
        f"step={(x_positions[-1]-x_positions[0])/(len(x_positions)-1):.4f}  "
        f"Y=[{y_positions[0]:.3f},{y_positions[-1]:.3f}] span={y_positions[-1]-y_positions[0]:.3f} "
        f"step={(y_positions[-1]-y_positions[0])/(len(y_positions)-1):.4f}",
        flush=True,
    )

    out_dir = args.out_dir if args.out_dir.is_absolute() else ROOT / args.out_dir
    hist_dir = out_dir / "histograms"
    clean_dir = out_dir / "_clean"
    hist_dir.mkdir(parents=True, exist_ok=True)
    clean_dir.mkdir(parents=True, exist_ok=True)

    base_path = (args.input / args.base_frame).resolve()
    static = json.loads((args.input / "static" / "scene.json").read_text(encoding="utf-8"))
    base_frame = json.loads(base_path.read_text(encoding="utf-8"))
    rel_min, rel_max = bike_rel_aabb(static, base_frame["bike"])

    sensor_origin = resolve_spad_origin(
        static,
        base_frame,
        override=list(args.spad_origin) if args.spad_origin is not None else None,
    )
    spad_xy = np.asarray(sensor_origin[:2], dtype=np.float64)
    print(
        f"[spad] origin={sensor_origin}  "
        f"source={'cli' if args.spad_origin is not None else 'frame/scene JSON'}  "
        f"LOS uses XY={spad_xy.tolist()}",
        flush=True,
    )

    # (position_id, requested_x, requested_y, actual_x, actual_y)
    # actual_* = bike.pos used for rendering (after optional NLOS clamp).
    jobs: list[tuple[int, float, float, float, float]] = []
    clamped_notes: list[dict] = []
    pid = 0
    for y in y_positions:
        for x in x_positions:
            req_x, req_y = float(x), float(y)
            act_x, act_y = req_x, req_y
            if not args.skip_safety_check:
                act_x, act_y, was = maybe_clamp_xy(
                    req_x,
                    req_y,
                    rel_min,
                    rel_max,
                    spad_xy,
                    clamp_safe=args.clamp_safe,
                )
                if was:
                    clamped_notes.append(
                        {
                            "position_id": pid,
                            "requested": [req_x, req_y],
                            "actual": [act_x, act_y],
                            "spad_xy_for_los": spad_xy.tolist(),
                        }
                    )
            jobs.append((pid, req_x, req_y, act_x, act_y))
            pid += 1
    if args.limit > 0:
        jobs = jobs[: args.limit]
    jobs = [j for j in jobs if j[0] >= args.start_id]
    LABEL_FIELDS = [
        "filename",
        "x",
        "y",
        "requested_x",
        "requested_y",
        "position_id",
        "noise_seed",
    ]
    if clamped_notes:
        print(f"[safety] clamped {len(clamped_notes)} positions south for full-AABB NLOS", flush=True)
    else:
        print(f"[safety] {len(jobs)} positions OK (full-AABB NLOS)", flush=True)
    if args.wall_layout == "redesign9":
        wall_grid, wall_meta = build_explicit_wall_grid(
            REDESIGN9_WALLS, sensor_origin, layout_name="redesign9"
        )
    elif args.wall_layout == "southband9":
        wall_grid, wall_meta = build_explicit_wall_grid(
            SOUTHBAND9_WALLS, sensor_origin, layout_name="southband9"
        )
    else:
        wall_grid, wall_meta = build_fixed_wall_grid(
            static,
            sensor_origin,
            focus_wall=[float(v) for v in args.focus_wall],
            patch_scale=float(args.patch_scale),
            zones=ZONES,
        )
    print(f"[wall] layout={args.wall_layout}:", flush=True)
    for iy in range(ZONES):
        for ix in range(ZONES):
            print(f"  grid[{iy},{ix}] = {wall_grid[iy, ix].tolist()}", flush=True)

    # OPL window: legacy shared, or scheme C′ per-wall starts + widened bins.
    probe_frame = json.loads(json.dumps(base_frame))
    probe_frame["spad_origin"] = sensor_origin
    nlos_cfg0 = {**rn.default_nlos_config(static), **static.get("nlos", {})}
    temporal_bins = int(TEMPORAL_BINS)
    cprime: dict | None = None
    if args.opl_mode == "per_wall_cprime":
        # Use ALL grid positions (actual after clamp), not just --limit jobs, so
        # bin_width covers the full 144-pose span even during preflight/limit runs.
        all_xy: list[tuple[float, float]] = []
        pid_tmp = 0
        for y in y_positions:
            for x in x_positions:
                req_x, req_y = float(x), float(y)
                act_x, act_y = req_x, req_y
                if not args.skip_safety_check:
                    act_x, act_y, _ = maybe_clamp_xy(
                        req_x, req_y, rel_min, rel_max, spad_xy, clamp_safe=args.clamp_safe
                    )
                all_xy.append((act_x, act_y))
                pid_tmp += 1
        cprime = resolve_per_wall_opl_cprime(
            wall_grid,
            sensor_origin,
            all_xy,
            float(args.bike_z),
            temporal_bins=temporal_bins,
        )
        start_opl = cprime["start_opl_grid"]  # (3,3)
        bin_width = float(cprime["bin_width_opl_m"])
        print(
            f"[opl] mode=per_wall_cprime  Δt={bin_width:.6f} m  bins={temporal_bins}  "
            f"span={temporal_bins * bin_width:.4f} m  "
            f"max_wall_span={cprime['max_wall_span_m']:.4f} m  "
            f"coverage={100 * cprime['coverage_all']:.2f}% "
            f"({cprime['n_paths_in']}/{cprime['n_paths_total']})",
            flush=True,
        )
        print(
            f"{'W':>2} {'RT_min':>10} {'RT_max':>10} {'span':>8} {'start':>10} "
            f"{'end':>10} {'cov':>7} {'tbin':>12}",
            flush=True,
        )
        for w in cprime["per_wall"]:
            print(
                f"{w['wall_index']:2d} {w['RT_min']:10.4f} {w['RT_max']:10.4f} "
                f"{w['span']:8.4f} {w['start_opl']:10.4f} {w['end_opl']:10.4f} "
                f"{100 * w['coverage']:6.1f}% "
                f"[{w['theo_bin_min']:.2f},{w['theo_bin_max']:.2f}]",
                flush=True,
            )
        if cprime["coverage_all"] < 1.0 - 1e-12:
            print(
                f"[opl] FAIL: coverage {100 * cprime['coverage_all']:.2f}% < 100% — abort",
                flush=True,
            )
            return 1
        preflight_path = out_dir / "opl_cprime_preflight.json"
        dump = {
            k: v
            for k, v in cprime.items()
            if k not in ("start_opl_grid", "rt_min_grid", "rt_max_grid")
        }
        dump["start_opl_grid"] = np.asarray(cprime["start_opl_grid"]).tolist()
        dump["rt_min_grid"] = np.asarray(cprime["rt_min_grid"]).tolist()
        dump["rt_max_grid"] = np.asarray(cprime["rt_max_grid"]).tolist()
        preflight_path.write_text(json.dumps(dump, indent=2), encoding="utf-8")
        print(f"[opl] wrote {preflight_path}", flush=True)
        if args.preflight_opl:
            print("[preflight-opl] 100% coverage OK — exit before render", flush=True)
            return 0
        opl_info = {"mode": "per_wall_cprime"}
    else:
        start_opl, bin_width, temporal_bins, opl_info = resolve_time_axis(
            static, probe_frame, nlos_cfg0
        )
        print(
            f"[opl] mode=legacy start={float(start_opl):.4f} m  Δt={bin_width:.4f} m  "
            f"bins={temporal_bins}  span={temporal_bins * bin_width:.4f} m  "
            f"auto={opl_info.get('mode')}",
            flush=True,
        )
        if args.preflight_opl:
            print("[preflight-opl] legacy mode has no per-wall table; exiting", flush=True)
            return 0

    dataset_name = args.dataset_name or out_dir.name
    if args.opl_mode == "per_wall_cprime" and cprime is not None:
        opl_axis_meta = {
            "unit": "meters of optical path length (OPL)",
            "mode": "per_wall_cprime",
            "bin_width_opl_m": bin_width,
            "temporal_bins": temporal_bins,
            "physical_span_m": temporal_bins * bin_width,
            "opl_of_bin_i": "start_opl[iy,ix] + i * bin_width",
            "start_opl_grid_m": np.asarray(cprime["start_opl_grid"]).tolist(),
            "rt_min_grid_m": np.asarray(cprime["rt_min_grid"]).tolist(),
            "rt_max_grid_m": np.asarray(cprime["rt_max_grid"]).tolist(),
            "max_wall_span_m": cprime["max_wall_span_m"],
            "global_RT_min": cprime["global_RT_min"],
            "global_RT_max": cprime["global_RT_max"],
            "coverage_theoretical": cprime["coverage_all"],
            "per_wall": cprime["per_wall"],
            "note": (
                "Scheme C′: each wall uses its own start=RT_min over all bike poses; "
                "shared bin_width = max_wall_span / (bins-1) so RT_max maps to bin 127."
            ),
        }
    else:
        opl_axis_meta = {
            "unit": "meters of optical path length (OPL)",
            "mode": "legacy",
            "start_opl_m": float(start_opl),
            "bin_width_opl_m": bin_width,
            "temporal_bins": temporal_bins,
            "opl_of_bin_i": "start_opl + i * bin_width",
            "physical_span_m": temporal_bins * bin_width,
            "legacy_ref": "span locked to 512×0.02 m = 10.24 m",
            "auto_info": {k: opl_info[k] for k in list(opl_info)[:12]},
        }
    meta = {
        "dataset": dataset_name,
        "task": "location_regression",
        "input_shape": [ZONES, ZONES, temporal_bins],
        "n_positions": len(x_positions) * len(y_positions),
        "n_noise_per_position": int(args.n_noise),
        "n_samples_expected": len(x_positions) * len(y_positions) * int(args.n_noise),
        "x_positions_requested": x_positions,
        "y_positions_requested": y_positions,
        "positions_clamped_for_safety": clamped_notes,
        "wall_layout": args.wall_layout,
        "ordering": {
            "position_id": f"iy*{len(x_positions)}+ix; outer y_positions, inner x_positions",
            "sample_index": "global = position_id * n_noise + noise_seed; filename sample_{global+1:06d}.npy",
            "cube_layout": "histogram_layout=zones_y_zones_x_bins; cube[iy,ix,:]=H(t) at wall grid[iy,ix]",
            "wall_index": wall_meta.get(
                "layout",
                "iy = Z (low→high), ix = Y (low→high)",
            ),
        },
        "label": (
            "Training targets are x,y = actual bike.pos[0:2] after NLOS clamp "
            "(Chrono Z-up meters). requested_x/requested_y keep the grid query; "
            "never train on requested when it differs from actual."
        ),
        "labels_csv_columns": {
            "x": "actual bike.pos[0] used in render",
            "y": "actual bike.pos[1] used in render",
            "requested_x": "grid query x before clamp",
            "requested_y": "grid query y before clamp",
        },
        "bike_z": float(args.bike_z),
        "bike_rot": base_frame["bike"].get("rot"),
        "coordinate_system": "chrono_z_up",
        "spad_laser": {
            "sensor_origin": sensor_origin,
            "laser_origin": sensor_origin,
            "spad_xy_for_los": spad_xy.tolist(),
            "spad_source": "cli" if args.spad_origin is not None else "frame/scene JSON",
            "note": "confocal; fixed for all samples; LOS clamp uses real SPAD XY (not hardcoded)",
        },
        "relay_wall_scan": wall_meta,
        "opl_axis": opl_axis_meta,
        "render": {
            "api": "render_nlos_three_pixels.render_one_pixel",
            "film": "1×1 transient_hdr_film per call",
            "renders_per_clean_sample": ZONES * ZONES,
            "spp": int(args.spp),
            "variant": args.variant,
            "material_mode": args.material_mode,
            "material_note": (
                "retro: all hidden_bike parts → RetroreflectiveBSDF (vest yellow); "
                "relay_wall stays diffuse white. "
                "simple_diffuse: single AABB cube diffuse [0.18,0.40,0.76] + wall diffuse white."
            ),
            "intensity_photon_scale": float(args.intensity_scale),
            "poisson": "applied after clean; seeds 0..n_noise-1; no Mitsuba re-render",
        },
        "scene_state": (
            "Each render_one_pixel() rebuilds Mitsuba scene from the current frame dict "
            "(bike.pos) via mi.load_dict, then re-aims laser to the wall point. "
            "No persistent scene object is reused across calls."
        ),
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    np.save(out_dir / "zone_wall_points.npy", wall_grid.astype(np.float32))

    if args.dry_run:
        print(f"[dry-run] {len(jobs)} positions × {args.n_noise} noise → "
              f"{len(jobs) * args.n_noise} samples", flush=True)
        return 0

    if args.preflight_one_sample:
        jobs = jobs[:1]
        print(f"[preflight-one-sample] rendering only position_id={jobs[0][0]}", flush=True)

    mi.set_variant(args.variant)
    import mitransient as mitr  # noqa: F401
    from retroreflective_bsdf import register_retroreflective_bsdf

    register_retroreflective_bsdf()

    mitsuba_cfg = dict(static.get("mitsuba", {}))
    nlos_cfg = {**rn.default_nlos_config(static), **static.get("nlos", {})}

    labels_path = out_dir / "labels.csv"
    rows: list[dict] = []
    if args.resume and labels_path.is_file():
        with labels_path.open("r", encoding="utf-8", newline="") as f:
            raw_rows = list(csv.DictReader(f))
        # Normalize legacy rows (missing requested_*) onto current schema.
        for r in raw_rows:
            rows.append(
                {
                    "filename": r["filename"],
                    "x": r.get("x") or r.get("actual_x", ""),
                    "y": r.get("y") or r.get("actual_y", ""),
                    "requested_x": r.get("requested_x", r.get("x", "")),
                    "requested_y": r.get("requested_y", r.get("y", "")),
                    "position_id": r["position_id"],
                    "noise_seed": r["noise_seed"],
                }
            )
        have = {r["filename"] for r in rows}
    else:
        have = set()

    t0 = time.time()
    done = skip = fail = 0
    for pid, req_x, req_y, act_x, act_y in jobs:
        clean_path = clean_dir / f"pos_{pid:03d}_clean.npy"
        # Filenames for noise seeds of this position
        out_names = [
            f"sample_{pid * args.n_noise + seed + 1:06d}.npy" for seed in range(args.n_noise)
        ]
        if args.resume and all((hist_dir / n).is_file() for n in out_names):
            # Refresh labels for skipped positions so CSV always carries actual coords.
            for seed in range(args.n_noise):
                fname = out_names[seed]
                row = {
                    "filename": fname,
                    "x": f"{act_x:.6g}",
                    "y": f"{act_y:.6g}",
                    "requested_x": f"{req_x:.6g}",
                    "requested_y": f"{req_y:.6g}",
                    "position_id": str(pid),
                    "noise_seed": str(seed),
                }
                rows = [r for r in rows if r["filename"] != fname]
                rows.append(row)
            print(f"[pos {pid:03d}] SKIP (all {args.n_noise} noise files exist)", flush=True)
            skip += 1
            rows_sorted = sorted(
                rows,
                key=lambda r: (int(r["position_id"]), int(r["noise_seed"])),
            )
            with labels_path.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=LABEL_FIELDS)
                w.writeheader()
                w.writerows(rows_sorted)
            continue

        frame = json.loads(json.dumps(base_frame))
        frame["bike"]["pos"] = [float(act_x), float(act_y), float(args.bike_z)]
        frame["spad_origin"] = sensor_origin

        try:
            if args.resume and clean_path.is_file():
                clean = np.load(clean_path).astype(np.float32)
                print(f"[pos {pid:03d}] reuse clean {clean_path.name}", flush=True)
            else:
                clamp_note = (
                    f" (clamped from ({req_x:.4f},{req_y:.4f}))"
                    if (act_x, act_y) != (req_x, req_y)
                    else ""
                )
                print(
                    f"[pos {pid:03d}] render clean xy=({act_x:.4f},{act_y:.4f})"
                    f"{clamp_note} → 9×render_one_pixel spp={args.spp}",
                    flush=True,
                )
                clean = render_clean_cube(
                    static=static,
                    frame=frame,
                    mitsuba_cfg=mitsuba_cfg,
                    nlos_cfg=nlos_cfg,
                    wall_grid=wall_grid,
                    sensor_origin=sensor_origin,
                    start_opl=start_opl,
                    bin_width=bin_width,
                    temporal_bins=temporal_bins,
                    spp=int(args.spp),
                    intensity_scale=float(args.intensity_scale),
                    material_mode=str(args.material_mode),
                )
                if clean.shape != (ZONES, ZONES, temporal_bins):
                    raise RuntimeError(f"bad clean shape {clean.shape}")
                if float(clean.sum()) <= 0.0:
                    raise RuntimeError("empty clean histogram (sum=0)")
                np.save(clean_path, clean)

            for seed in range(args.n_noise):
                fname = out_names[seed]
                fpath = hist_dir / fname
                if args.resume and fpath.is_file():
                    # Still rewrite label row with actual coords.
                    pass
                else:
                    noisy = apply_poisson(clean, seed=seed)
                    np.save(fpath, noisy)
                row = {
                    "filename": fname,
                    "x": f"{act_x:.6g}",
                    "y": f"{act_y:.6g}",
                    "requested_x": f"{req_x:.6g}",
                    "requested_y": f"{req_y:.6g}",
                    "position_id": str(pid),
                    "noise_seed": str(seed),
                }
                rows = [r for r in rows if r["filename"] != fname]
                rows.append(row)
                have.add(fname)
            done += 1
            print(
                f"[pos {pid:03d}] OK clean_sum={float(clean.sum()):.4g} "
                f"→ wrote {args.n_noise} noisy samples",
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001
            fail += 1
            print(f"[pos {pid:03d}] FAIL: {exc}", flush=True)
            continue

        rows_sorted = sorted(
            rows,
            key=lambda r: (int(r["position_id"]), int(r["noise_seed"])),
        )
        with labels_path.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=LABEL_FIELDS)
            w.writeheader()
            w.writerows(rows_sorted)

    elapsed = time.time() - t0
    print(
        f"[done] positions_done={done} skip={skip} fail={fail} "
        f"elapsed={elapsed / 60:.1f} min → {out_dir}",
        flush=True,
    )
    if args.preflight_one_sample:
        print(
            f"[preflight-one-sample] finished (done={done} fail={fail}). "
            "Re-run without --preflight-one-sample for full dataset.",
            flush=True,
        )
        return 0 if fail == 0 else 1
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
