"""
墙面 confocal 阵列直方图：默认对齐 output_one_pixel_clean 时间窗，
空间参考 TMF8828 FOV，输出 (N, N, 128)。

示例：
  python render_nlos_spad_grid.py --zones 32 --output output_32x32_clean --simple-box --spp 1024
  python render_nlos_spad_grid.py --zones 32 --dry-run
  python render_nlos_spad_grid.py --zones 32 --output output_32x32_clean --resume
  python render_nlos_spad_grid.py --zones 1 --paper-opl --spp 512 --output output_paper_opl_test
  python render_nlos_spad_grid.py --paper-grid --scan-window bike_cover --spp 2048 \\
      --output data_bike/render_frame_01 --export-paper-dir data_bike --paper-frame-index 1
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

CROSSROADS = Path(__file__).resolve().parents[1] / "chrono-main" / "src" / "demos" / "vehicle" / "crossroads"
if str(CROSSROADS) not in sys.path:
    sys.path.insert(0, str(CROSSROADS))

import mitsuba as mi

import bike_model
import render_nlos_crossroads as rn
from render_nlos_ht_aggregate import apply_paper_nlos_render_preset
from render_nlos_three_pixels import render_one_pixel
from nlos_peak_gate import peak_after_late_gate, LATE_CUT

FOV_X_DEG, FOV_Y_DEG = 41.0, 52.0
# Time axis: keep the *physical* OPL coverage of the legacy 512×0.02 m pipeline.
# Only the number of bins changes → Δt scales as 512/N.
REF_TEMPORAL_BINS = 512
REF_BIN_WIDTH_OPL = 0.02
OPL_SPAN_M = REF_TEMPORAL_BINS * REF_BIN_WIDTH_OPL  # 10.24 m fixed light-path window
NUM_BINS = 128
START_OPL = 5.0  # physical window start [m]; auto-OPL may shift this with the scene
BIN_WIDTH_OPL = OPL_SPAN_M / NUM_BINS  # 0.08 m = 0.02 × (512/128)
DEFAULT_FOCUS_WALL = [3.5, -8.0, 1.24]
# 与 output_32x32_solid_cube 对齐的扫描窗中心（墙面 YZ）
SOLID_CUBE_FOCUS_WALL = [3.5, -8.0, 1.75]


def wall_face_x(static: dict, wall_id: str = "wall_south_e") -> float:
    box = next(b for b in static["static_boxes"] if b["id"] == wall_id)
    return float(box["pos"][0]) - float(box["size"][0]) * 0.5


def fov_patch_size(distance_m: float, scale: float = 1.0) -> tuple[float, float]:
    half_w = distance_m * math.tan(math.radians(FOV_X_DEG * 0.5))
    half_h = distance_m * math.tan(math.radians(FOV_Y_DEG * 0.5))
    return 2.0 * half_w * scale, 2.0 * half_h * scale


def wall_yz_bounds(static: dict, wall_id: str = "wall_south_e") -> tuple[float, float, float, float]:
    box = next(b for b in static["static_boxes"] if b["id"] == wall_id)
    py, pz = float(box["pos"][1]), float(box["pos"][2])
    sy, sz = float(box["size"][1]), float(box["size"][2])
    return py - 0.5 * sy, py + 0.5 * sy, pz - 0.5 * sz, pz + 0.5 * sz


def clamp_patch_to_wall(
    center_y: float,
    center_z: float,
    patch_w: float,
    patch_h: float,
    y_min: float,
    y_max: float,
    z_min: float,
    z_max: float,
    *,
    margin: float = 0.05,
) -> tuple[float, float, float, float]:
    y0, y1 = y_min + margin, y_max - margin
    z0, z1 = z_min + margin, z_max - margin
    max_w = max(0.2, y1 - y0)
    max_h = max(0.2, z1 - z0)
    pw = min(patch_w, max_w)
    ph = min(patch_h, max_h)
    cy = float(np.clip(center_y, y0 + 0.5 * pw, y1 - 0.5 * pw))
    cz = float(np.clip(center_z, z0 + 0.5 * ph, z1 - 0.5 * ph))
    return cy, cz, pw, ph


def spad_aim_wall_yz(
    face_x: float,
    sensor_origin: list[float] | np.ndarray,
    aim_xyz: list[float] | np.ndarray,
) -> tuple[float, float]:
    """SPAD→aim 射线与 relay wall 平面 x=face_x 的交点 (Y, Z)。"""
    ox, oy, oz = (float(v) for v in sensor_origin)
    ax, ay, az = (float(v) for v in aim_xyz)
    dx = ax - ox
    if abs(dx) < 1e-9:
        return ay, az
    t = (float(face_x) - ox) / dx
    return oy + t * (ay - oy), oz + t * (az - oz)


def zone_wall_points(
    face_x: float,
    center_y: float,
    center_z: float,
    patch_w: float,
    patch_h: float,
    *,
    zones_h: int,
    zones_w: int,
) -> np.ndarray:
    ys = center_y + (np.arange(zones_w) + 0.5) / zones_w * patch_w - 0.5 * patch_w
    zs = center_z + (np.arange(zones_h) + 0.5) / zones_h * patch_h - 0.5 * patch_h
    grid = np.zeros((zones_h, zones_w, 3), dtype=np.float64)
    for iy, z in enumerate(zs):
        for ix, y in enumerate(ys):
            grid[iy, ix] = [face_x, float(y), float(z)]
    return grid


def bike_world_aabb(static: dict, bike: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """World-axis AABB of all bike/rider parts → (xyz_min, xyz_max, center)."""
    corners = np.vstack(
        [
            np.asarray(
                bike_model.part_world_corners(part, bike["pos"], bike.get("rot")),
                dtype=np.float64,
            )
            for part in bike_model.get_bike_parts(static)
        ]
    )
    xyz_min = corners.min(axis=0)
    xyz_max = corners.max(axis=0)
    return xyz_min, xyz_max, 0.5 * (xyz_min + xyz_max)


def expected_bin_union(
    wall_pt,
    static: dict,
    bike: dict,
    *,
    start_opl: float,
    bin_w: float,
) -> tuple[int, float]:
    """
    Confocal expected bin: 2*|wall - nearest_point_on_outer_AABB|.
    Same model as solid_cube overview（外接盒，不是细管最近点——细管会使 expected 几乎常数/径向圆斑）。
    """
    from nlos_geometry_expect import nearest_point_on_oriented_box

    xyz_min, xyz_max, center = bike_world_aabb(static, bike)
    size = (xyz_max - xyz_min).tolist()
    npt = nearest_point_on_oriented_box(wall_pt, center.tolist(), size, [1.0, 0.0, 0.0, 0.0])
    opl = 2.0 * float(np.linalg.norm(np.asarray(wall_pt, dtype=np.float64) - npt))
    return int(round((opl - start_opl) / bin_w)), opl


def bike_cover_yz(
    static: dict,
    bike: dict,
    wall_bounds: tuple[float, float, float, float],
    *,
    pad_y: float = 0.60,
    pad_z: float = 0.50,
) -> tuple[float, float, float, float, float, float]:
    """整车+骑手墙面 YZ 覆盖窗（含边距）。返回 y0,y1,z0,z1,cy,cz。"""
    y_min, y_max, z_min, z_max = wall_bounds
    fy0, fy1, fz0, fz1 = bike_model.combined_footprint_yz(
        bike_model.get_bike_parts(static), bike["pos"], bike.get("rot")
    )
    y0 = fy0 - pad_y
    y1 = fy1 + pad_y
    z0 = max(z_min + 0.02, fz0 - pad_z)
    z1 = min(z_max - 0.02, fz1 + pad_z)
    # 夹到墙面
    y0 = max(y_min + 0.02, y0)
    y1 = min(y_max - 0.02, y1)
    cy = 0.5 * (y0 + y1)
    cz = 0.5 * (z0 + z1)
    return y0, y1, z0, z1, cy, cz


def resolve_scan_window(
    mode: str,
    *,
    face_x: float,
    sensor_origin,
    bike: dict,
    static: dict,
    focus_wall: list[float],
    patch_scale: float,
    wall_bounds: tuple[float, float, float, float],
    spacing: float | None = None,
    mas_center: list[float] | None = None,
) -> tuple[float, float, float, float, str, int | None, int | None]:
    """
    返回 (cy, cz, patch_w, patch_h, note, zones_h_or_None, zones_w_or_None)。

    solid_cube — 与 output_32x32_solid_cube 同一墙面窗（对比基线）
    bike_wide  — 车体 footprint + 边距（固定 zones 时用）
    bike_cover — 囊括整车+人；若给 spacing，则按点距自动定网格与窗大小
    fov        — --focus-wall + FOV×patch_scale（旧默认）
    """
    y_min, y_max, z_min, z_max = wall_bounds

    if mode == "solid_cube":
        cy, cz = float(SOLID_CUBE_FOCUS_WALL[1]), float(SOLID_CUBE_FOCUS_WALL[2])
        dist_tmp = math.sqrt(
            sum(([face_x, cy, cz][i] - float(sensor_origin[i])) ** 2 for i in range(3))
        )
        patch_w, patch_h = fov_patch_size(dist_tmp, scale=patch_scale)
        cy, cz, patch_w, patch_h = clamp_patch_to_wall(
            cy, cz, patch_w, patch_h, y_min, y_max, z_min, z_max
        )
        return cy, cz, patch_w, patch_h, "match output_32x32_solid_cube", None, None

    if mode in ("bike_wide", "bike_cover"):
        # 网格数由 --zones 固定（默认 32×32，不可被 spacing 改掉）
        # 窗必须罩住整车+人；--spacing 只把窗拉大到至少 N×spacing
        y0, y1, z0, z1, cy, cz = bike_cover_yz(static, bike, wall_bounds)
        need_w = y1 - y0
        need_h = z1 - z0
        if mode == "bike_wide" and spacing is None:
            min_w, min_h = 2.40, 2.20
            patch_w = max(need_w, min_w)
            patch_h = max(need_h, min_h)
        else:
            patch_w, patch_h = need_w, need_h
            if spacing is not None:
                sp = float(spacing)
                if sp <= 1e-6:
                    raise SystemExit("--spacing must be > 0")
                # 调用方传入 zones 后再算；此处先按 need，main 里用 N*spacing 放大
                patch_w = need_w
                patch_h = need_h
        cy, cz, patch_w, patch_h = clamp_patch_to_wall(
            cy, cz, patch_w, patch_h, y_min, y_max, z_min, z_max
        )
        note = f"cover full bike+rider (need {need_w:.2f}×{need_h:.2f}m); zones fixed by --zones"
        return cy, cz, patch_w, patch_h, note, None, None

    if mode == "mas_spad":
        # MAS：SPAD 在孔径平面平移 → relay wall 虚拟孔径同向平移（保持罩住 bike cover 窗）
        y0, y1, z0, z1, cy_bike, cz_bike = bike_cover_yz(static, bike, wall_bounds)
        patch_w = y1 - y0
        patch_h = z1 - z0
        if mas_center is not None:
            ref_y, ref_z = float(mas_center[1]), float(mas_center[2])
        else:
            ref_y, ref_z = float(sensor_origin[1]), float(sensor_origin[2])
        cy = float(cy_bike) + float(sensor_origin[1]) - ref_y
        cz = float(cz_bike) + float(sensor_origin[2]) - ref_z
        cy, cz, patch_w, patch_h = clamp_patch_to_wall(
            cy, cz, patch_w, patch_h, y_min, y_max, z_min, z_max
        )
        note = (
            f"MAS wall patch shifts with SPAD ΔY={float(sensor_origin[1]) - ref_y:+.3f} "
            f"ΔZ={float(sensor_origin[2]) - ref_z:+.3f} → center=({cy:.3f},{cz:.3f})"
        )
        return cy, cz, patch_w, patch_h, note, None, None

    # fov
    cy, cz = float(focus_wall[1]), float(focus_wall[2])
    dist_tmp = math.sqrt(
        sum(([face_x, cy, cz][i] - float(sensor_origin[i])) ** 2 for i in range(3))
    )
    patch_w, patch_h = fov_patch_size(dist_tmp, scale=patch_scale)
    cy, cz, patch_w, patch_h = clamp_patch_to_wall(
        cy, cz, patch_w, patch_h, y_min, y_max, z_min, z_max
    )
    return cy, cz, patch_w, patch_h, "FOV×patch_scale at --focus-wall", None, None


def expected_bin(wall_pt, ref_pt, start_opl: float, bin_w: float) -> int:
    """Point-target expected: 2 * |wall - ref| (legacy)."""
    opl = 2.0 * math.sqrt(sum((float(wall_pt[i]) - float(ref_pt[i])) ** 2 for i in range(3)))
    return int(round((opl - start_opl) / bin_w))


def expected_bin_full_nlos(
    wall_pt,
    sensor_origin: list[float],
    static: dict,
    bike: dict,
    start_opl: float,
    bin_w: float,
) -> tuple[int, float]:
    """World OPL: 2|SPAD−wall| + 2|wall−bike| (paper 3-bounce hidden return)."""
    sensor = np.asarray(sensor_origin, dtype=np.float64)
    wall = np.asarray(wall_pt, dtype=np.float64)
    d_sr = float(np.linalg.norm(wall - sensor))
    samples = bike_model.sample_bike_surfaces(static, bike["pos"], bike.get("rot"), n=5)
    opl_min = float("inf")
    opl_max = 0.0
    for ref, _w in samples:
        d_rb = float(np.linalg.norm(wall - np.asarray(ref, dtype=np.float64)))
        opl = 2.0 * d_sr + 2.0 * d_rb
        opl_min = min(opl_min, opl)
        opl_max = max(opl_max, opl)
    if not np.isfinite(opl_min):
        opl_min = 2.0 * d_sr
    opl_mid = 0.5 * (opl_min + opl_max)
    return int(round((opl_mid - start_opl) / bin_w)), opl_mid


def expected_first_bounce_bin(
    wall_pt,
    sensor_origin: list[float],
    start_opl: float,
    bin_w: float,
) -> tuple[int, float]:
    """1-bounce peak: round-trip SPAD ↔ wall."""
    wall = np.asarray(wall_pt, dtype=np.float64)
    sensor = np.asarray(sensor_origin, dtype=np.float64)
    opl_1b = 2.0 * float(np.linalg.norm(wall - sensor))
    fb = int(round((opl_1b - start_opl) / bin_w))
    return fb, opl_1b


def main() -> None:
    ap = argparse.ArgumentParser(description="Confocal wall grid → (N,N,128)")
    ap.add_argument("--input", default=str(Path(__file__).resolve().parent))
    ap.add_argument("--frame", default="frame_000000.json")
    ap.add_argument("--variant", default="cuda_ad_rgb")
    ap.add_argument("--spp", type=int, default=1024)
    ap.add_argument(
        "--zones",
        type=int,
        default=32,
        help="N×N 墙面阵列（硬性，默认 32→1024 点，不会被 --spacing 改掉）",
    )
    ap.add_argument(
        "--spacing",
        type=float,
        default=None,
        help="目标点距 (m)。固定 N×N 下把扫描窗拉到至少 N×spacing，且不小于整车+人覆盖窗",
    )
    ap.add_argument("--temporal-bins", type=int, default=NUM_BINS)
    ap.add_argument("--start-opl", type=float, default=START_OPL)
    ap.add_argument("--bin-width-opl", type=float, default=BIN_WIDTH_OPL)
    ap.add_argument("--focus-wall", nargs=3, type=float, default=DEFAULT_FOCUS_WALL, metavar=("X", "Y", "Z"))
    ap.add_argument("--patch-scale", type=float, default=0.3)
    ap.add_argument(
        "--intensity-scale",
        type=float,
        default=None,
        help="Mitsuba intensity → photon counts (default: nlos.intensity_photon_scale or 1e6)",
    )
    ap.add_argument(
        "--scan-window",
        choices=("solid_cube", "bike_wide", "bike_cover", "fov", "mas_spad"),
        default="solid_cube",
        help="墙面扫描窗: mas_spad=SPAD 指向墙交点(MAS)|bike_cover=固定世界窗|fov|...",
    )
    ap.add_argument(
        "--fit-bike",
        action="store_true",
        help="(已弃用) 等同 --scan-window bike_wide 的更紧版本；请改用 --scan-window",
    )
    ap.add_argument(
        "--mas-center",
        nargs=3,
        type=float,
        default=None,
        metavar=("X", "Y", "Z"),
        help="MAS 孔径网格中心（mas_spad 模式下 wall patch 相对此点平移）",
    )
    ap.add_argument("--output", default="output_32x32_clean")
    ap.add_argument("--simple-box", action="store_true", default=True)
    ap.add_argument("--no-simple-box", action="store_true")
    ap.add_argument("--diffuse", action="store_true")
    ap.add_argument(
        "--boost-wheels",
        action="store_true",
        help="强化两轮 retro、压低车架/骑手；轮高墙点可用更高 spp",
    )
    ap.add_argument(
        "--wheel-spp-mult",
        type=float,
        default=3.0,
        help="--boost-wheels 时，墙点 Z 落在轮带内的 spp 倍数（默认 3）",
    )
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--resume", action="store_true", help="从 checkpoint 续跑")
    ap.add_argument("--checkpoint-every", type=int, default=32)
    ap.add_argument(
        "--paper-opl",
        action="store_true",
        help="论文光路：全 OPL + filter_bounces=-1（保留 1b 峰）+ account_first_and_last_bounces",
    )
    ap.add_argument(
        "--paper-grid",
        action="store_true",
        help="论文 SPAD 阵列：10×10=100 墙点（等同 --zones 10，原生渲染，非 32×32 下采样）",
    )
    ap.add_argument(
        "--export-paper-dir",
        type=Path,
        default=None,
        help="渲染完成后导出 paper iter_*.npy 到该目录（配合 --paper-frame-index）",
    )
    ap.add_argument("--paper-frame-index", type=int, default=1, help="iter_{n}.npy 的 n")
    ap.add_argument("--paper-capture-name", default="bike_reconstruction")
    args = ap.parse_args()

    if args.paper_grid:
        args.zones = 10

    root = Path(args.input)
    out = Path(args.output)
    if not out.is_absolute():
        out = root / out
    out.mkdir(parents=True, exist_ok=True)

    static = json.loads((root / "static" / "scene.json").read_text(encoding="utf-8"))
    frame = json.loads((root / "frames" / args.frame).read_text(encoding="utf-8"))
    bike = frame["bike"]

    face_x = wall_face_x(static)
    nlos_cfg = {**rn.default_nlos_config(static), **static.get("nlos", {})}
    intensity_scale = float(
        args.intensity_scale
        if args.intensity_scale is not None
        else nlos_cfg.get("intensity_photon_scale", 1e6)
    )
    if args.paper_opl:
        nlos_cfg = apply_paper_nlos_render_preset(nlos_cfg)
        print("  [paper-opl] full_nlos_bike window, filter_bounces=-1 (keep 1b peak), account_first_and_last_bounces=True")
    rw = rn.resolve_relay_wall({**nlos_cfg, "relay_wall_id": "wall_south_e"}, static["static_boxes"])
    if frame.get("spad_origin"):
        sensor_origin = [float(x) for x in frame["spad_origin"]]
    elif frame.get("nlos", {}).get("sensor_origin") and frame.get("nlos", {}).get("sensor_mount") == "fixed":
        sensor_origin = [float(x) for x in frame["nlos"]["sensor_origin"]]
    else:
        sensor_origin = rn.resolve_device_origin(frame, nlos_cfg, rw["default_sensor_origin"])
    y_min, y_max, z_min, z_max = wall_yz_bounds(static)

    scan_mode = args.scan_window
    if args.fit_bike:
        scan_mode = "bike_cover"
        print("  [warn] --fit-bike is deprecated; using --scan-window bike_cover")
    if args.spacing is not None and scan_mode == "solid_cube":
        scan_mode = "bike_cover"
        print("  [info] --spacing set → scan_window=bike_cover (full bike+rider, zones unchanged)")

    zones_h = zones_w = int(args.zones)
    if zones_h < 1 or zones_w < 1:
        raise SystemExit("--zones must be >= 1")

    cy, cz, patch_w, patch_h, scan_note, _auto_h, _auto_w = resolve_scan_window(
        scan_mode,
        face_x=face_x,
        sensor_origin=sensor_origin,
        bike=bike,
        static=static,
        focus_wall=list(args.focus_wall),
        patch_scale=args.patch_scale,
        wall_bounds=(y_min, y_max, z_min, z_max),
        spacing=args.spacing,
        mas_center=list(args.mas_center) if args.mas_center is not None else None,
    )
    # 固定 N×N：用 --spacing 只拉宽窗（≥ N×spacing），永不改点数
    if args.spacing is not None and scan_mode in ("bike_cover", "bike_wide", "mas_spad"):
        sp = float(args.spacing)
        patch_w = max(patch_w, zones_w * sp)
        patch_h = max(patch_h, zones_h * sp)
        cy, cz, patch_w, patch_h = clamp_patch_to_wall(
            cy, cz, patch_w, patch_h, y_min, y_max, z_min, z_max
        )
        scan_note = (
            f"cover bike+rider; fixed {zones_h}×{zones_w}; "
            f"target spacing {sp:.3f}m → patch {patch_w:.3f}×{patch_h:.3f}m"
        )

    wall_center = [face_x, cy, cz]
    dist = math.sqrt(sum((wall_center[i] - float(sensor_origin[i])) ** 2 for i in range(3)))
    grid = zone_wall_points(face_x, cy, cz, patch_w, patch_h, zones_h=zones_h, zones_w=zones_w)
    spacing_y = patch_w / zones_w
    spacing_z = patch_h / zones_h
    try:
        ref = bike_model.get_reference_part(static)
        ref_pt = list(bike_model.world_part_center(bike["pos"], bike.get("rot"), ref["offset"]))
    except Exception:
        ref_pt = list(bike["pos"])

    # Expected bins (confocal mid-path vs paper full NLOS path)
    exp_bins = np.zeros((zones_h, zones_w), dtype=np.int32)
    exp_opls = np.zeros((zones_h, zones_w), dtype=np.float64)
    exp_fb_bins = np.zeros((zones_h, zones_w), dtype=np.int32)
    for iy in range(zones_h):
        for ix in range(zones_w):
            if args.paper_opl:
                ebin, eopl = expected_bin_full_nlos(
                    grid[iy, ix],
                    sensor_origin,
                    static,
                    bike,
                    start_opl=args.start_opl,
                    bin_w=args.bin_width_opl,
                )
                fb, _ = expected_first_bounce_bin(
                    grid[iy, ix], sensor_origin, args.start_opl, args.bin_width_opl
                )
            else:
                ebin, eopl = expected_bin_union(
                    grid[iy, ix],
                    static,
                    bike,
                    start_opl=args.start_opl,
                    bin_w=args.bin_width_opl,
                )
                fb = -1
            exp_bins[iy, ix] = ebin
            exp_opls[iy, ix] = eopl
            exp_fb_bins[iy, ix] = fb

    mid_y, mid_x = zones_h // 2, zones_w // 2
    print(f"=== confocal wall grid → ({zones_h}, {zones_w}, {args.temporal_bins}) ===")
    print(
        f"  points={zones_h * zones_w}  FOV=({FOV_X_DEG},{FOV_Y_DEG})  "
        f"patch_scale={args.patch_scale}  scan_window={scan_mode}"
    )
    print(f"  scan_note={scan_note}")
    print(f"  temporal: bins={args.temporal_bins} start_opl={args.start_opl} bin_width={args.bin_width_opl}")
    print(f"  sensor_origin={sensor_origin}")
    print(f"  wall_center={wall_center}  dist={dist:.3f} m")
    print(f"  patch YxZ ≈ {patch_w:.3f} x {patch_h:.3f} m | spacing ΔY={spacing_y:.3f} ΔZ={spacing_z:.3f} m")
    print(f"  expected_model={'full_nlos 2|SPAD-wall|+2|wall-bike|' if args.paper_opl else '2*|wall - nearest_outer_AABB|'}  ref_center={ref_pt}")
    print(f"  expected OPL range: [{float(exp_opls.min()):.3f}, {float(exp_opls.max()):.3f}] m")
    print(f"  expected bin range: [{int(exp_bins.min())}, {int(exp_bins.max())}]")
    print(f"  center zone [{mid_y},{mid_x}] wall={grid[mid_y, mid_x].tolist()} exp_bin={int(exp_bins[mid_y, mid_x])}")
    print(f"  corner[0,0]={grid[0, 0].tolist()} bin={int(exp_bins[0, 0])} | "
          f"[{zones_h-1},{zones_w-1}]={grid[zones_h-1, zones_w-1].tolist()} bin={int(exp_bins[zones_h-1, zones_w-1])}")
    print(f"  output={out}")

    if args.dry_run:
        np.save(out / "zone_wall_points.npy", grid.astype(np.float32))
        np.save(out / "expected_bins.npy", exp_bins)
        print("[dry-run] wrote zone_wall_points.npy / expected_bins.npy only")
        return

    mi.set_variant(args.variant)
    import mitransient as mitr  # noqa: F401
    from retroreflective_bsdf import register_retroreflective_bsdf

    register_retroreflective_bsdf()

    mitsuba_cfg = dict(static.get("mitsuba", {}))
    nlos_cfg.update(
        scan_type="confocal",
        include_bike=True,
        include_car=False,
        temporal_bins=args.temporal_bins,
        start_opl=args.start_opl,
        bin_width_opl=args.bin_width_opl,
        fixed_temporal_bins=True,
        film_width=zones_w,
        film_height=zones_h,
    )
    if not args.paper_opl:
        nlos_cfg["filter_bounces"] = -1

    render_cfg = dict(nlos_cfg)
    lbo = rn.estimate_laser_bounce_opl(static, frame, render_cfg)
    start_opl, temporal_bins, opl_info = rn.resolve_confocal_render_opl_window(
        static, frame, render_cfg, lbo
    )
    args.start_opl = float(start_opl)
    args.temporal_bins = int(temporal_bins)
    args.bin_width_opl = float(render_cfg.get("bin_width_opl", args.bin_width_opl))

    # Re-quantize the *same* physical OPL length onto N bins:
    #   Δt = OPL_SPAN_M / N , start_opl stays the physical window origin (meters).
    # paper_opl below may widen Δt further if the scene NLOS span exceeds OPL_SPAN_M.
    args.bin_width_opl = float(OPL_SPAN_M) / max(int(args.temporal_bins), 1)
    render_cfg["bin_width_opl"] = args.bin_width_opl
    render_cfg["start_opl"] = args.start_opl

    if args.paper_opl:
        fb_opl = 2.0 * float(dist)  # round-trip SPAD ↔ wall center
        nlos_min = float(opl_info.get("full_nlos_opl_min", args.start_opl))
        nlos_max = float(opl_info.get("full_nlos_opl_max", args.start_opl))
        lead = float(nlos_cfg.get("opl_margin", 1.0))
        tail = float(nlos_cfg.get("opl_tail_margin", 1.5))
        win_start = max(0.0, min(fb_opl, nlos_min) - lead)
        win_end = nlos_max + tail
        span = max(win_end - win_start, args.bin_width_opl)
        min_bw = span / max(args.temporal_bins, 1)
        if min_bw > args.bin_width_opl:
            args.bin_width_opl = min_bw
        args.start_opl = win_start
        render_cfg["start_opl"] = args.start_opl
        render_cfg["bin_width_opl"] = args.bin_width_opl
        opl_info["paper_1b_opl_m"] = fb_opl
        opl_info["paper_window_start"] = win_start
        opl_info["paper_window_end"] = win_start + args.temporal_bins * args.bin_width_opl
        print(
            f"  paper window: 1b OPL≈{fb_opl:.2f} m, NLOS [{nlos_min:.2f},{nlos_max:.2f}] m "
            f"→ start={win_start:.3f} span={span:.2f} m"
        )

    nlos_cfg.update(render_cfg)
    cube = np.zeros((zones_h, zones_w, args.temporal_bins), dtype=np.float32)
    print(
        f"  OPL window: start={args.start_opl:.3f} bins={args.temporal_bins} "
        f"bin_width={args.bin_width_opl:.4f} mode={opl_info.get('mode', '?')}"
    )
    if args.paper_opl and "full_nlos_opl_min" in opl_info:
        print(
            f"  full_nlos OPL [{opl_info['full_nlos_opl_min']:.3f}, "
            f"{opl_info['full_nlos_opl_max']:.3f}] m"
        )

    for iy in range(zones_h):
        for ix in range(zones_w):
            if args.paper_opl:
                ebin, eopl = expected_bin_full_nlos(
                    grid[iy, ix],
                    sensor_origin,
                    static,
                    bike,
                    start_opl=args.start_opl,
                    bin_w=args.bin_width_opl,
                )
                fb, _ = expected_first_bounce_bin(
                    grid[iy, ix], sensor_origin, args.start_opl, args.bin_width_opl
                )
            else:
                ebin, eopl = expected_bin_union(
                    grid[iy, ix],
                    static,
                    bike,
                    start_opl=args.start_opl,
                    bin_w=args.bin_width_opl,
                )
                fb = -1
            exp_bins[iy, ix] = ebin
            exp_opls[iy, ix] = eopl
            exp_fb_bins[iy, ix] = fb
    lo_bin = int(np.floor((float(exp_opls.min()) - args.start_opl) / args.bin_width_opl))
    hi_bin = int(np.ceil((float(exp_opls.max()) - args.start_opl) / args.bin_width_opl))
    lo_bin = max(0, lo_bin)
    hi_bin = max(lo_bin, min(args.temporal_bins - 1, hi_bin))
    suggested_gate_bins = [lo_bin, hi_bin]
    if args.paper_opl and (exp_fb_bins >= 0).any():
        fb_med = int(np.median(exp_fb_bins[exp_fb_bins >= 0]))
        lo1 = max(0, suggested_gate_bins[0] - fb_med)
        hi1 = max(lo1, min(args.temporal_bins - 1, suggested_gate_bins[1] - fb_med))
        suggested_gate_bins_after_1b = [lo1, hi1]
    else:
        suggested_gate_bins_after_1b = None

    rn.ensure_nlos_max_depth(mitsuba_cfg, nlos_cfg)

    if args.boost_wheels:
        material_mode = "retro_wheels"
    elif args.no_simple_box and not args.diffuse:
        material_mode = "retro"
    elif args.diffuse:
        material_mode = "diffuse"
    else:
        material_mode = "simple_diffuse"

    # 轮带 Z：hub±radius（用于局部加 spp）
    wheel_z0, wheel_z1 = 0.0, 0.8
    try:
        zs_w = []
        for part in bike_model.get_bike_parts(static):
            if not bike_model.is_wheel_part(part):
                continue
            hub = bike_model.world_part_center(bike["pos"], bike.get("rot"), part["offset"])
            rr = bike_model.wheel_radius(part)
            zs_w.extend([hub[2] - rr, hub[2] + rr])
        if zs_w:
            wheel_z0 = float(min(zs_w)) - 0.05
            wheel_z1 = float(max(zs_w)) + 0.05
    except Exception:
        pass
    print(
        f"  material_mode={material_mode}  spp={args.spp}"
        + (
            f"  boost_wheels: Z∈[{wheel_z0:.2f},{wheel_z1:.2f}] ×{args.wheel_spp_mult}"
            if args.boost_wheels
            else ""
        ),
        flush=True,
    )

    ckpt = out / "checkpoint.npz"
    done = 0
    if args.resume and ckpt.exists():
        data = np.load(ckpt)
        if tuple(data["cube"].shape) == cube.shape:
            cube = data["cube"].astype(np.float32)
            done = int(data["done"])
            print(f"  resume from checkpoint done={done}/{zones_h * zones_w}")
        else:
            print("  checkpoint shape mismatch, starting fresh")

    total = zones_h * zones_w
    k = 0
    for iy in range(zones_h):
        for ix in range(zones_w):
            k += 1
            if k <= done:
                continue
            wall_pt = grid[iy, ix].tolist()
            print(
                f"  [{k:04d}/{total}] zone[{iy},{ix}] wall={wall_pt} "
                f"expected_bin={int(exp_bins[iy, ix])}",
                flush=True,
            )
            spp_use = int(args.spp)
            if args.boost_wheels and wheel_z0 <= float(wall_pt[2]) <= wheel_z1:
                spp_use = max(spp_use, int(round(args.spp * float(args.wheel_spp_mult))))
            intensity = render_one_pixel(
                static,
                frame,
                mitsuba_cfg,
                nlos_cfg,
                wall_pt,
                temporal_bins=args.temporal_bins,
                start_opl=args.start_opl,
                bin_width=args.bin_width_opl,
                spp=spp_use,
                sensor_origin=sensor_origin,
                vest_only=False,
                material_mode=material_mode,
            )
            cube[iy, ix] = intensity.astype(np.float32)
            seg = intensity[:LATE_CUT]
            peak = int(np.argmax(seg)) if seg.size and float(seg.max()) > 0 else -1
            print(
                f"       peak_bin={peak} (cut>={LATE_CUT}) nonzero={(intensity > 0).sum()} "
                f"sum={float(intensity.sum()):.4g}",
                flush=True,
            )
            if args.checkpoint_every > 0 and (k % args.checkpoint_every == 0 or k == total):
                np.savez_compressed(ckpt, cube=cube, done=np.int32(k))
                print(f"       checkpoint @ {k}/{total}", flush=True)

    if intensity_scale != 1.0:
        cube *= np.float32(intensity_scale)
        print(f"  intensity_photon_scale={intensity_scale:g} applied to histogram", flush=True)

    assert cube.shape == (zones_h, zones_w, args.temporal_bins)
    np.save(out / "spad_histogram.npy", cube)
    np.save(out / "zone_wall_points.npy", grid.astype(np.float32))
    np.save(out / "expected_bins.npy", exp_bins)

    # 大网格（如 64×64）跳过逐 zone 落盘，避免数千个小文件拖慢收尾
    if total <= 1024:
        zones_dir = out / "zones"
        zones_dir.mkdir(exist_ok=True)
        for iy in range(zones_h):
            for ix in range(zones_w):
                np.save(
                    zones_dir / f"zone_{iy:02d}_{ix:02d}_histogram.npy",
                    cube[iy, ix].astype(np.float32),
                )

    peak_bins, energy, valid, gated = peak_after_late_gate(cube, late_cut=LATE_CUT)
    np.save(out / "peak_bins.npy", peak_bins)
    np.save(out / "energy_map.npy", energy)
    np.save(out / "peak_valid.npy", valid.astype(np.uint8))
    np.save(out / "spad_histogram_gated.npy", gated)

    meta = {
        "based_on": "output_one_pixel_clean",
        "paper_grid": bool(args.paper_grid),
        "paper_nlos_render": bool(args.paper_opl),
        "account_first_and_last_bounces": bool(nlos_cfg.get("account_first_and_last_bounces", False)),
        "filter_bounces": int(nlos_cfg.get("filter_bounces", -1)),
        "opl_mode": opl_info.get("mode"),
        "histogram_shape": list(cube.shape),
        "histogram_layout": "zones_y_zones_x_bins",
        "scan_mode": "confocal_per_zone",
        "num_wall_points": int(total),
        "zones": [zones_h, zones_w],
        "start_opl": args.start_opl,
        "bin_width_opl": args.bin_width_opl,
        "temporal_bins": args.temporal_bins,
        "spp": args.spp,
        "intensity_photon_scale": intensity_scale,
        "boost_wheels": bool(args.boost_wheels),
        "wheel_spp_mult": float(args.wheel_spp_mult) if args.boost_wheels else 1.0,
        "material_mode": material_mode,
        "sensor_origin": [float(x) for x in sensor_origin],
        "wall_center": wall_center,
        "fov_patch_size_yz_m": [patch_w, patch_h],
        "patch_scale": args.patch_scale,
        "fov_deg": [FOV_X_DEG, FOV_Y_DEG],
        "ref_point": [float(x) for x in ref_pt],
        "scan_window": scan_mode,
        "scan_note": scan_note,
        "expected_model": (
            "2|SPAD-wall|+2|wall-bike| full NLOS OPL"
            if args.paper_opl
            else "2*|wall_point - nearest_point_on_outer_AABB| (bike+rider world AABB)"
        ),
        "expected_opl_range_m": [float(exp_opls.min()), float(exp_opls.max())],
        "suggested_gate_bins": suggested_gate_bins,
        "suggested_gate_bins_after_1b": suggested_gate_bins_after_1b,
        "expected_first_bounce_bin_median": int(np.median(exp_fb_bins[exp_fb_bins >= 0]))
        if args.paper_opl and (exp_fb_bins >= 0).any()
        else None,
        "first_bounce_opl_m": float(opl_info.get("paper_1b_opl_m", 0.0) or 0.0)
        if args.paper_opl
        else None,
        "first_bounce_bin": int(
            round((float(opl_info.get("paper_1b_opl_m", 0)) - args.start_opl) / args.bin_width_opl)
        )
        if args.paper_opl and opl_info.get("paper_1b_opl_m")
        else None,
        "full_nlos_opl_min": opl_info.get("full_nlos_opl_min"),
        "full_nlos_opl_max": opl_info.get("full_nlos_opl_max"),
        "peak_gate": {
            "late_cut": LATE_CUT,
            "note": "gated = raw with bins >= late_cut zeroed; peak = argmax on gated",
            "n_valid": int(valid.sum()),
        },
        "files": {
            "spad_histogram.npy": f"float32 ({zones_h}, {zones_w}, {args.temporal_bins}) raw",
            "zones/zone_IY_IX_histogram.npy": f"float32 ({args.temporal_bins},) per confocal point",
            "spad_histogram_gated.npy": f"float32; bins>={LATE_CUT} zeroed",
            "expected_bins.npy": "int32 nearest outer-AABB surface expected",
            "peak_bins.npy": "int32 argmax on gated; -1 invalid",
            "peak_valid.npy": "uint8",
            "energy_map.npy": "float32 gated sum",
        },
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    try:
        import matplotlib.pyplot as plt

        peak_show = peak_bins.astype(np.float32)
        peak_show[~valid] = np.nan
        # 物理墙面 YZ（便于对照两个车轮位置）
        y0, y1 = float(grid[0, 0, 1]), float(grid[0, -1, 1])
        z0, z1 = float(grid[0, 0, 2]), float(grid[-1, 0, 2])
        # 像素中心 → extent 外扩半格
        dy = (y1 - y0) / max(zones_w - 1, 1) if zones_w > 1 else patch_w
        dz = (z1 - z0) / max(zones_h - 1, 1) if zones_h > 1 else patch_h
        extent = [y0 - 0.5 * dy, y1 + 0.5 * dy, z0 - 0.5 * dz, z1 + 0.5 * dz]

        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.0))
        im0 = axes[0].imshow(energy, origin="lower", cmap="magma", extent=extent, aspect="auto")
        axes[0].set_title(f"energy (bins<{LATE_CUT})")
        axes[0].set_xlabel("Y (m)")
        axes[0].set_ylabel("Z (m)")
        fig.colorbar(im0, ax=axes[0], fraction=0.046)
        im1 = axes[1].imshow(peak_show, origin="lower", cmap="viridis", extent=extent, aspect="auto")
        axes[1].set_title(f"peak bin (cut>={LATE_CUT})")
        axes[1].set_xlabel("Y (m)")
        fig.colorbar(im1, ax=axes[1], fraction=0.046)
        im2 = axes[2].imshow(exp_bins, origin="lower", cmap="viridis", extent=extent, aspect="auto")
        axes[2].set_title("expected (outer AABB)")
        axes[2].set_xlabel("Y (m)")
        fig.colorbar(im2, ax=axes[2], fraction=0.046)

        # 在 energy 上标出两轮真值圆（侧视投影到墙 YZ）
        try:
            from matplotlib.patches import Circle

            for part in bike_model.get_bike_parts(static):
                if not bike_model.is_wheel_part(part):
                    continue
                hub = bike_model.world_part_center(bike["pos"], bike.get("rot"), part["offset"])
                rr = bike_model.wheel_radius(part)
                for ax in (axes[0], axes[1]):
                    ax.add_patch(
                        Circle(
                            (hub[1], hub[2]),
                            rr,
                            fill=False,
                            ec="cyan",
                            lw=1.2,
                            ls="--",
                        )
                    )
                    ax.plot(hub[1], hub[2], "c+", ms=8)
        except Exception:
            pass

        fig.suptitle(f"{zones_h}×{zones_w} confocal (late-noise gate >= {LATE_CUT})")
        fig.tight_layout()
        fig.savefig(out / "overview_maps.png", dpi=160)
        plt.close(fig)

        # peak vs expected difference
        diff = np.full(exp_bins.shape, np.nan, dtype=np.float32)
        diff[valid] = peak_bins[valid].astype(np.float32) - exp_bins[valid].astype(np.float32)
        figd, axesd = plt.subplots(1, 2, figsize=(9, 3.6))
        imd0 = axesd[0].imshow(exp_bins, origin="lower", cmap="viridis")
        axesd[0].set_title("expected bin (outer AABB)")
        figd.colorbar(imd0, ax=axesd[0], fraction=0.046)
        vmax = float(np.nanmax(np.abs(diff))) if np.isfinite(diff).any() else 1.0
        vmax = max(vmax, 1.0)
        imd1 = axesd[1].imshow(diff, origin="lower", cmap="coolwarm", vmin=-vmax, vmax=vmax)
        axesd[1].set_title("peak − expected")
        figd.colorbar(imd1, ax=axesd[1], fraction=0.046)
        if np.isfinite(diff).any():
            figd.suptitle(
                f"Δbin mean={float(np.nanmean(diff)):.2f}  "
                f"mae={float(np.nanmean(np.abs(diff))):.2f}  "
                f"valid={int(valid.sum())}/{total}"
            )
        figd.tight_layout()
        figd.savefig(out / "peak_vs_expected.png", dpi=160)
        plt.close(figd)

        # 3×3 adjacent zones around geometric center (readable patch, not raw/gated overlay)
        if zones_h >= 3 and zones_w >= 3:
            iy0 = max(0, mid_y - 1)
            ix0 = max(0, mid_x - 1)
            iy0 = min(iy0, zones_h - 3)
            ix0 = min(ix0, zones_w - 3)
            bins = np.arange(args.temporal_bins)
            fig2, axes2 = plt.subplots(3, 3, figsize=(10, 8), sharex=True, sharey=True)
            for dy in range(3):
                for dx in range(3):
                    iy, ix = iy0 + dy, ix0 + dx
                    ax = axes2[dy, dx]
                    ax.plot(bins, cube[iy, ix], lw=0.8, color="C0")
                    ax.axvline(int(exp_bins[iy, ix]), color="r", ls="--", lw=0.8, alpha=0.75)
                    ax.set_title(f"({iy},{ix})", fontsize=9)
                    ax.set_xlim(0, args.temporal_bins)
                    if dy == 2:
                        ax.set_xlabel("bin")
                    if dx == 0:
                        ax.set_ylabel("counts")
            fig2.suptitle(
                f"3×3 adjacent zones from ({iy0},{ix0})  | red dashed = expected",
                fontsize=11,
            )
            fig2.tight_layout()
            fig2.savefig(out / "patch_3x3_histograms.png", dpi=160)
            plt.close(fig2)
    except Exception as exc:  # noqa: BLE001
        print(f"plot skipped: {exc}")

    if ckpt.exists():
        ckpt.unlink()
    print(f"\nSaved {out / 'spad_histogram.npy'}  shape={cube.shape}")
    print(f"Saved {total} per-zone histograms under {zones_dir}")
    print(f"Gated peaks valid={int(valid.sum())}/{total}  folder={out}")

    if args.export_paper_dir is not None:
        from export_paper_frame import export_paper_iter_from_render

        export_root = args.export_paper_dir
        if not export_root.is_absolute():
            export_root = root / export_root
        iter_path = export_paper_iter_from_render(
            out,
            export_root,
            frame_index=int(args.paper_frame_index),
            capture_name=str(args.paper_capture_name),
        )
        print(f"Paper iter export -> {iter_path}")


if __name__ == "__main__":
    main()
