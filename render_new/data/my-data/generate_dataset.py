#!/usr/bin/env python3
"""Generate DENALI-layout bike NLOS dataset under workspace/render_new/data/my-data/.

Factor design (→ 36_000 exploded samples):
  15 yaw (0°, 24°, …, 336°) × 2 materials (a=full retro, b=vest-only retro)
  × 2 sizes (small/large) × 2 lighting (lightoff/lighton)
  × 100 locations (10×10) × 3 Poisson repeats

Layout (mirrors DENALI raw captures)::

  render_new/data/my-data/
    assets/bike_positions.json
    metadata.json
    data/
      y00a_small_3x3_lightoff_NLOSdata/spad_histogram/000.npy  # (3,3,3,128)
      ...
    _clean/{object}_{size}/{loc:03d}.npy   # shared by lighton/lightoff

Does not modify render_new fixed pipelines; only imports helpers.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

MY_DATA = Path(__file__).resolve().parent
WORKSPACE = MY_DATA.parents[2]
RENDER = WORKSPACE / "render_new"
CROSSROADS = WORKSPACE / "chrono-main" / "src" / "demos" / "vehicle" / "crossroads"
for p in (str(RENDER), str(CROSSROADS)):
    if p not in sys.path:
        sys.path.insert(0, p)

import mitsuba as mi  # noqa: E402

mi.set_variant("cuda_ad_rgb")

import bike_model  # noqa: E402
import render_nlos_crossroads as rn  # noqa: E402
from generate_denali0902_dataset import (  # noqa: E402
    SOUTHBAND9_WALLS,
    TEMPORAL_BINS,
    ZONES,
    apply_poisson,
    assert_full_aabb_nlos,
    bike_rel_aabb,
    build_explicit_wall_grid,
    maybe_clamp_xy,
    render_clean_cube,
    resolve_per_wall_opl_cprime,
    resolve_spad_origin,
)
from render_nlos_three_pixels import render_one_pixel  # noqa: E402
from retroreflective_bsdf import register_retroreflective_bsdf  # noqa: E402

# ---------------------------------------------------------------------------
# Factor tables
# ---------------------------------------------------------------------------
N_YAW = 15
YAW_STEP_DEG = 24.0
MATERIALS = ("a", "b")  # a=full-bike retro, b=upper-body-only retro
MATERIAL_MODE = {"a": "retro", "b": "retro"}
VEST_ONLY = {"a": False, "b": False}
# material b: keep only these hidden parts (scene has no reflective_vest)
TARGET_PARTS = {
    "a": None,
    "b": ["rider_torso", "rider_head", "arm_right", "arm_left"],
}
SIZES = {
    "small": 1.0,
    "large": 1.15,
}
LIGHTINGS = ("lightoff", "lighton")
N_GRID = 10
N_REPEATS = 3
# v5 safe box (shared across all objects once positions are pre-clamped)
X_MIN, X_MAX = -1.0, 1.0
Y_MIN, Y_MAX = -13.6, -11.6
BIKE_Z = 0.35
BASE_ROT = [0.6755902076, 0.0, 0.0, 0.7372773368]
SPP_DEFAULT = 2048
INTENSITY_SCALE = 1e6
# lighton: ambient pedestal + slight gain (post-process; no re-render)
LIGHTON_GAIN = 1.05
LIGHTON_AMBIENT = 8.0


def object_name(yaw_idx: int, mat: str) -> str:
    return f"y{yaw_idx:02d}{mat}"


def folder_name(obj: str, size: str, lighting: str) -> str:
    return f"{obj}_{size}_3x3_{lighting}_NLOSdata"


def quat_mul_wxyz(q1: list[float], q2: list[float]) -> list[float]:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return [
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ]


def quat_yaw_z(deg: float) -> list[float]:
    half = math.radians(deg) * 0.5
    return [math.cos(half), 0.0, 0.0, math.sin(half)]


def bike_rot_for_yaw(yaw_idx: int) -> list[float]:
    """Extra yaw about +Z on top of the Chrono base bike quaternion."""
    return quat_mul_wxyz(quat_yaw_z(yaw_idx * YAW_STEP_DEG), BASE_ROT)


def scale_bike_static(static: dict, scale: float) -> dict:
    """Deep-copy static and uniformly scale bike_model part geometry."""
    if abs(scale - 1.0) < 1e-12:
        return static
    out = copy.deepcopy(static)
    parts = out.get("dynamic_proxies", {}).get("bike_model", {}).get("parts")
    if not parts:
        return out
    for p in parts:
        if "offset" in p:
            p["offset"] = [float(v) * scale for v in p["offset"]]
        if "size" in p:
            p["size"] = [float(v) * scale for v in p["size"]]
        if "a" in p:
            p["a"] = [float(v) * scale for v in p["a"]]
        if "b" in p:
            p["b"] = [float(v) * scale for v in p["b"]]
        for key in ("radius", "thickness", "section"):
            if key in p:
                p[key] = float(p[key]) * scale
    return out


def rel_aabb_for(static: dict, bike_template: dict, rot: list[float], scale: float):
    st = scale_bike_static(static, scale)
    tmpl = copy.deepcopy(bike_template)
    tmpl["rot"] = rot
    if "size" in tmpl:
        tmpl["size"] = [float(v) * scale for v in tmpl["size"]]
    return bike_rel_aabb(st, tmpl), st


def render_clean_cube_ex(
    *,
    static: dict,
    frame: dict,
    mitsuba_cfg: dict,
    nlos_cfg: dict,
    wall_grid: np.ndarray,
    sensor_origin: list[float],
    start_opl: np.ndarray,
    bin_width: float,
    temporal_bins: int,
    spp: int,
    intensity_scale: float,
    material_mode: str,
    vest_only: bool,
    target_parts: list[str] | None = None,
) -> np.ndarray:
    """Like generate_denali0902_dataset.render_clean_cube + vest_only/target_parts."""
    if not vest_only and not target_parts:
        return render_clean_cube(
            static=static,
            frame=frame,
            mitsuba_cfg=mitsuba_cfg,
            nlos_cfg=nlos_cfg,
            wall_grid=wall_grid,
            sensor_origin=sensor_origin,
            start_opl=start_opl,
            bin_width=bin_width,
            temporal_bins=temporal_bins,
            spp=spp,
            intensity_scale=intensity_scale,
            material_mode=material_mode,
        )

    cube = np.zeros((ZONES, ZONES, temporal_bins), dtype=np.float32)
    start_grid = np.asarray(start_opl, dtype=np.float64).reshape(ZONES, ZONES)
    cfg = dict(nlos_cfg)
    cfg.update(
        scan_type="confocal",
        include_bike=True,
        include_car=False,
        temporal_bins=temporal_bins,
        start_opl=float(start_grid[0, 0]),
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
            s0 = float(start_grid[iy, ix])
            cfg["start_opl"] = s0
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
                vest_only=bool(vest_only),
                target_parts=target_parts,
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


def make_noisy_stack(clean: np.ndarray, lighting: str, loc_id: int) -> np.ndarray:
    """Return (3, 3, 3, 128): repeats × zones × bins."""
    reps = []
    for seed in range(N_REPEATS):
        base_seed = loc_id * 100 + seed
        if lighting == "lightoff":
            lam = clean
            s = base_seed
        else:
            lam = np.clip(clean.astype(np.float64) * LIGHTON_GAIN + LIGHTON_AMBIENT, 0.0, None)
            s = base_seed + 10_000
        reps.append(apply_poisson(lam.astype(np.float32), s))
    return np.stack(reps, axis=0).astype(np.float32)


def build_positions(
    static: dict,
    bike_template: dict,
    spad_xy: np.ndarray,
) -> list[dict]:
    """10×10 grid inside v5 box, Y pulled south if needed for worst-case AABB."""
    # Worst-case relative AABB over all yaw × size
    rel_min = np.array([np.inf, np.inf, np.inf], dtype=np.float64)
    rel_max = np.array([-np.inf, -np.inf, -np.inf], dtype=np.float64)
    for yi in range(N_YAW):
        rot = bike_rot_for_yaw(yi)
        for scale in SIZES.values():
            (rmin, rmax), _ = rel_aabb_for(static, bike_template, rot, scale)
            rel_min = np.minimum(rel_min, rmin)
            rel_max = np.maximum(rel_max, rmax)

    xs = np.linspace(X_MIN, X_MAX, N_GRID)
    ys = np.linspace(Y_MIN, Y_MAX, N_GRID)
    positions: list[dict] = []
    loc = 0
    for y in ys:
        for x in xs:
            req_x, req_y = float(x), float(y)
            act_x, act_y, clamped = maybe_clamp_xy(
                req_x, req_y, rel_min, rel_max, spad_xy, clamp_safe=True
            )
            # Extra: ensure still safe
            assert_full_aabb_nlos(act_x, act_y, BIKE_Z, rel_min, rel_max, spad_xy)
            positions.append(
                {
                    "capture_number": loc,
                    "frame_key": f"frame{loc}_tag1",
                    "requested_x": req_x,
                    "requested_y": req_y,
                    "x": act_x,
                    "y": act_y,
                    "z": BIKE_Z,
                    "clamped": bool(clamped),
                }
            )
            loc += 1
    return positions


def write_assets(positions: list[dict], sensor_origin: list[float]) -> Path:
    assets = MY_DATA / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    # DENALI-compatible key style + explicit table
    tag_map = {p["frame_key"]: [p["x"], p["y"], p["z"]] for p in positions}
    (assets / "bike_positions.json").write_text(
        json.dumps(tag_map, indent=2), encoding="utf-8"
    )
    (assets / "bike_positions_table.json").write_text(
        json.dumps(
            {
                "n_positions": len(positions),
                "grid": f"{N_GRID}x{N_GRID}",
                "x_range": [X_MIN, X_MAX],
                "y_range": [Y_MIN, Y_MAX],
                "sensor_origin": sensor_origin,
                "ordering": "outer y (south→north), inner x (west→east); loc=iy*10+ix",
                "positions": positions,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return assets / "bike_positions.json"


def iter_object_specs(limit_objects: int = 0):
    n = 0
    for yi in range(N_YAW):
        for mat in MATERIALS:
            for size_name, scale in SIZES.items():
                yield {
                    "yaw_idx": yi,
                    "yaw_deg": yi * YAW_STEP_DEG,
                    "mat": mat,
                    "object": object_name(yi, mat),
                    "size": size_name,
                    "scale": scale,
                    "vest_only": VEST_ONLY[mat],
                    "target_parts": TARGET_PARTS[mat],
                    "material_mode": MATERIAL_MODE[mat],
                    "rot": bike_rot_for_yaw(yi),
                }
                n += 1
                if limit_objects > 0 and n >= limit_objects:
                    return


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, default=RENDER)
    ap.add_argument("--base-frame", default="frames/frame_000000.json")
    ap.add_argument("--spp", type=int, default=SPP_DEFAULT)
    ap.add_argument("--variant", default="cuda_ad_rgb")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="1 spec × 2 locs, low spp")
    ap.add_argument("--limit-objects", type=int, default=0, help="Only first N object×size specs")
    ap.add_argument("--limit-locations", type=int, default=0, help="Only first N locations")
    ap.add_argument("--start-object", type=int, default=0, help="Skip first N object×size specs")
    ap.add_argument("--write-assets-only", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        args.spp = min(args.spp, 128)
        args.limit_objects = 1
        args.limit_locations = 2
        args.resume = True

    data_root = MY_DATA / "data"
    clean_root = MY_DATA / "_clean"
    data_root.mkdir(parents=True, exist_ok=True)
    clean_root.mkdir(parents=True, exist_ok=True)

    static = json.loads((args.input / "static" / "scene.json").read_text(encoding="utf-8"))
    base_frame = json.loads((args.input / args.base_frame).read_text(encoding="utf-8"))
    sensor_origin = resolve_spad_origin(static, base_frame, override=None)
    spad_xy = np.asarray(sensor_origin[:2], dtype=np.float64)

    positions = build_positions(static, base_frame["bike"], spad_xy)
    pos_path = write_assets(positions, sensor_origin)
    print(f"[assets] wrote {pos_path} ({len(positions)} locations)", flush=True)

    wall_grid, wall_meta = build_explicit_wall_grid(
        SOUTHBAND9_WALLS, sensor_origin, layout_name="southband9"
    )
    bike_xy = [(p["x"], p["y"]) for p in positions]
    cprime = resolve_per_wall_opl_cprime(
        wall_grid, sensor_origin, bike_xy, BIKE_Z, temporal_bins=TEMPORAL_BINS
    )
    if cprime["coverage_all"] < 1.0 - 1e-12:
        print(f"[opl] FAIL coverage={cprime['coverage_all']}", flush=True)
        return 1
    start_opl = cprime["start_opl_grid"]
    bin_width = float(cprime["bin_width_opl_m"])
    print(
        f"[opl] C′ Δt={bin_width:.6f} m  coverage={100 * cprime['coverage_all']:.1f}%",
        flush=True,
    )

    specs = list(iter_object_specs(limit_objects=args.limit_objects))
    specs = specs[args.start_object :]
    locs = positions[: args.limit_locations] if args.limit_locations > 0 else positions

    n_folders = len(specs) * len(LIGHTINGS)
    n_files = n_folders * len(locs)
    n_exploded = n_files * N_REPEATS
    print(
        f"[plan] specs={len(specs)} lights={len(LIGHTINGS)} locs={len(locs)} "
        f"→ folders={n_folders} npy={n_files} exploded={n_exploded}",
        flush=True,
    )

    meta = {
        "dataset": "my-data",
        "task": "location_regression",
        "layout": "DENALI raw capture folders",
        "input_shape_per_file": [N_REPEATS, ZONES, ZONES, TEMPORAL_BINS],
        "exploded_sample_shape": [ZONES, ZONES, TEMPORAL_BINS],
        "factors": {
            "n_yaw": N_YAW,
            "yaw_step_deg": YAW_STEP_DEG,
            "materials": {
                "a": "full-bike RetroreflectiveBSDF",
                "b": "upper-body-only RetroreflectiveBSDF (torso/head/arms)",
            },
            "sizes": SIZES,
            "lightings": {
                "lightoff": "Poisson(clean)",
                "lighton": f"Poisson(clean*{LIGHTON_GAIN}+{LIGHTON_AMBIENT})",
            },
            "n_locations": N_GRID * N_GRID,
            "n_repeats": N_REPEATS,
        },
        "n_object_size_specs": N_YAW * len(MATERIALS) * len(SIZES),
        "n_folders_expected": N_YAW * len(MATERIALS) * len(SIZES) * len(LIGHTINGS),
        "n_files_expected": N_YAW * len(MATERIALS) * len(SIZES) * len(LIGHTINGS) * N_GRID * N_GRID,
        "n_exploded_samples_expected": 36000,
        "wall_layout": wall_meta,
        "opl_cprime": {
            "bin_width_opl_m": bin_width,
            "temporal_bins": TEMPORAL_BINS,
            "coverage_all": cprime["coverage_all"],
            "start_opl_grid_m": np.asarray(start_opl).tolist(),
        },
        "spad_laser": {
            "sensor_origin": sensor_origin,
            "note": "fixed confocal; bike moves (DENALI-style)",
        },
        "render": {
            "spp": int(args.spp),
            "intensity_photon_scale": INTENSITY_SCALE,
            "variant": args.variant,
        },
        "bike_positions": "assets/bike_positions.json",
    }
    (MY_DATA / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    opl_dump = {
        k: (np.asarray(v).tolist() if hasattr(v, "tolist") else v)
        for k, v in cprime.items()
        if k not in ("start_opl_grid", "rt_min_grid", "rt_max_grid")
    }
    opl_dump["start_opl_grid"] = np.asarray(start_opl).tolist()
    opl_dump["rt_min_grid"] = np.asarray(cprime["rt_min_grid"]).tolist()
    opl_dump["rt_max_grid"] = np.asarray(cprime["rt_max_grid"]).tolist()
    (MY_DATA / "opl_cprime_preflight.json").write_text(
        json.dumps(opl_dump, indent=2), encoding="utf-8"
    )

    if args.write_assets_only or args.dry_run:
        print("[done] assets/metadata only" if args.write_assets_only else "[dry-run] ok", flush=True)
        return 0

    register_retroreflective_bsdf()
    mi.set_variant(args.variant)
    import mitransient as mitr  # noqa: F401
    mitsuba_cfg = dict(static.get("mitsuba", {}))
    nlos_cfg = {**rn.default_nlos_config(static), **static.get("nlos", {})}

    t0 = time.time()
    done_files = 0
    for si, spec in enumerate(specs):
        st_scaled = scale_bike_static(static, spec["scale"])
        clean_dir = clean_root / f"{spec['object']}_{spec['size']}"
        clean_dir.mkdir(parents=True, exist_ok=True)

        for lighting in LIGHTINGS:
            out_dir = data_root / folder_name(spec["object"], spec["size"], lighting)
            hist_dir = out_dir / "spad_histogram"
            hist_dir.mkdir(parents=True, exist_ok=True)

        print(
            f"[spec {si + 1}/{len(specs)}] {spec['object']}_{spec['size']} "
            f"yaw={spec['yaw_deg']:.0f}° parts={spec['target_parts'] or 'all'}",
            flush=True,
        )

        for p in locs:
            loc = int(p["capture_number"])
            clean_path = clean_dir / f"{loc:03d}.npy"
            if clean_path.is_file() and args.resume:
                clean = np.load(clean_path)
            else:
                frame = copy.deepcopy(base_frame)
                frame["spad_origin"] = sensor_origin
                frame["bike"]["pos"] = [p["x"], p["y"], BIKE_Z]
                frame["bike"]["rot"] = spec["rot"]
                if "size" in frame["bike"]:
                    frame["bike"]["size"] = [
                        float(v) * spec["scale"] for v in frame["bike"]["size"]
                    ]
                t_r = time.time()
                clean = render_clean_cube_ex(
                    static=st_scaled,
                    frame=frame,
                    mitsuba_cfg=mitsuba_cfg,
                    nlos_cfg=nlos_cfg,
                    wall_grid=wall_grid,
                    sensor_origin=sensor_origin,
                    start_opl=start_opl,
                    bin_width=bin_width,
                    temporal_bins=TEMPORAL_BINS,
                    spp=int(args.spp),
                    intensity_scale=INTENSITY_SCALE,
                    material_mode=spec["material_mode"],
                    vest_only=bool(spec["vest_only"]),
                    target_parts=spec["target_parts"],
                )
                np.save(clean_path, clean.astype(np.float32))
                print(
                    f"  loc {loc:03d} clean {clean.shape}  "
                    f"sum={float(clean.sum()):.1f}  {time.time() - t_r:.1f}s",
                    flush=True,
                )

            for lighting in LIGHTINGS:
                out_path = (
                    data_root
                    / folder_name(spec["object"], spec["size"], lighting)
                    / "spad_histogram"
                    / f"{loc:03d}.npy"
                )
                if out_path.is_file() and args.resume:
                    done_files += 1
                    continue
                stack = make_noisy_stack(clean, lighting, loc)
                if stack.shape != (N_REPEATS, ZONES, ZONES, TEMPORAL_BINS):
                    raise RuntimeError(f"bad stack shape {stack.shape} at {out_path}")
                np.save(out_path, stack)
                done_files += 1

        print(
            f"  spec done; files≈{done_files}  elapsed={time.time() - t0:.0f}s",
            flush=True,
        )

    print(
        f"[done] wrote under {data_root}  files_touched≈{done_files}  "
        f"elapsed={time.time() - t0:.1f}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
