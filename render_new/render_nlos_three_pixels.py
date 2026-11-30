"""
NLOS confocal 三像素瞬态直方图渲染（反光背心 Retroreflective BSDF）。

用途：
  在 relay wall（wall_south_e 的 -X 面）上选取 3 个 confocal 像素，
  分别渲染 512-bin 瞬态直方图 H(t)，观察峰值 bin 随墙面照射点 (Y,Z) 的移动。

默认三像素（Y/Z 同时大幅偏移，峰值 bin 明显分离）：
  P0: [3.5, -8.0,  1.24]  基准
  P1: [3.5, -6.5,  2.10]  Y+1.5, Z+0.86  → 峰值 bin ~125
  P2: [3.5, -9.5,  0.65]  Y-1.5, Z-0.59  → 峰值 bin ~153

运行示例：
  python render_nlos_three_pixels.py --input D:/chrono/workspace/render_new --spp 4096
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# 路径：加载 Chrono crossroads 场景构建模块
# ---------------------------------------------------------------------------
CROSSROADS = Path(__file__).resolve().parents[1] / "chrono-main" / "src" / "demos" / "vehicle" / "crossroads"
if str(CROSSROADS) not in sys.path:
    sys.path.insert(0, str(CROSSROADS))

import mitsuba as mi

import bike_model
import render_nlos_crossroads as rn
from render_nlos_ht_aggregate import build_scene_dict_fixed, focus_confocal_zup, transient_curve

VEST_RETRO_COLOR = [0.99, 0.99, 0.95]  # near-unity bright yellow/white retro
RELAY_DIFFUSE_ALBEDO = [0.38, 0.38, 0.40]  # relay + south wall (NLOS bounce)
BG_DIFFUSE_ALBEDO = [0.22, 0.22, 0.24]  # roads / bulky walls: suppress clutter
ENV_DIFFUSE_ALBEDO = RELAY_DIFFUSE_ALBEDO  # backward-compat alias


def default_wall_pixels(face_x: float, bike_y: float, bike_z_top: float) -> list[tuple[str, list[float]]]:
    """三个默认墙面 confocal 像素：基准 + Y/Z 大幅偏移两点。"""
    return [
        ("P0_mid", [face_x, bike_y, bike_z_top]),
        ("P1_y_plus_z_high", [face_x, bike_y + 1.5, bike_z_top + 0.86]),
        ("P2_y_minus_z_low", [face_x, bike_y - 1.5, bike_z_top - 0.59]),
    ]


def apply_dim_environment_diffuse(scene_dict: dict, albedo=None) -> None:
    """Relay/south wall stay mid-gray; roads and bulky walls go darker."""
    relay_albedo = list(albedo or RELAY_DIFFUSE_ALBEDO)
    relay = {"type": "diffuse", "reflectance": {"type": "rgb", "value": relay_albedo}}
    bg = {"type": "diffuse", "reflectance": {"type": "rgb", "value": list(BG_DIFFUSE_ALBEDO)}}
    for key, shape in scene_dict.items():
        if not isinstance(shape, dict):
            continue
        if key in ("relay_wall", "wall_south_e"):
            shape["bsdf"] = relay
        elif key.startswith("wall_") or key.startswith("road_"):
            shape["bsdf"] = bg


def apply_reflective_retro(scene_dict: dict, static: dict) -> None:
    """
    隐藏自行车/人：近单位 retroreflective；墙/地面/路边：低 albedo diffuse。
    不用 simple_diffuse AABB。
    """
    from retroreflective_bsdf import register_retroreflective_bsdf, retroreflective_bsdf_dict

    register_retroreflective_bsdf()
    retro = retroreflective_bsdf_dict(VEST_RETRO_COLOR)
    for key in scene_dict:
        if key.startswith("hidden_bike"):
            scene_dict[key]["bsdf"] = retro
    apply_dim_environment_diffuse(scene_dict)

def apply_official_diffuse(scene_dict: dict, static: dict) -> None:
    """
    按官方 NLOS 示例材质：
      - relay_wall: diffuse reflectance = [1, 1, 1]
      - 隐藏自行车各部件: diffuse（使用部件自身颜色）
    """
    if "relay_wall" in scene_dict and isinstance(scene_dict["relay_wall"], dict):
        scene_dict["relay_wall"]["bsdf"] = {
            "type": "diffuse",
            "reflectance": {"type": "rgb", "value": [1.0, 1.0, 1.0]},
        }

    parts = {p["id"]: p for p in bike_model.get_bike_parts(static)}
    for key, shape in scene_dict.items():
        if not key.startswith("hidden_bike_") or not isinstance(shape, dict):
            continue
        part_id = key[len("hidden_bike_") :]
        color = parts.get(part_id, {}).get("color", [0.5, 0.5, 0.5])
        shape["bsdf"] = {
            "type": "diffuse",
            "reflectance": {"type": "rgb", "value": color},
        }


def apply_simple_diffuse_box(scene_dict: dict, frame: dict) -> None:
    """
    官方风格：墙面白 diffuse + 自行车整块 AABB diffuse。
    大目标面元能让 hidden-geometry 采样覆盖一段连续光程，得到连续 H(t)。
    """
    if "relay_wall" in scene_dict and isinstance(scene_dict["relay_wall"], dict):
        scene_dict["relay_wall"]["bsdf"] = {
            "type": "diffuse",
            "reflectance": {"type": "rgb", "value": [1.0, 1.0, 1.0]},
        }

    for key in list(scene_dict.keys()):
        if key.startswith("hidden_bike"):
            del scene_dict[key]

    bike = frame["bike"]
    pos, size = bike["pos"], bike.get("size", [1.18, 0.62, 1.78])
    qw, qx, qy, qz = bike.get("rot", [1, 0, 0, 0])
    yaw = math.degrees(
        math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
    )
    sx, sy, sz = size
    cx, cy, cz = pos
    tr = (
        mi.ScalarTransform4f()
        .translate([cx, cy, cz])
        .rotate([0, 0, 1], yaw)
        .scale([sx * 0.5, sy * 0.5, sz * 0.5])
    )
    scene_dict["hidden_bike_proxy"] = {
        "type": "cube",
        "id": "hidden_bike_proxy",
        "to_world": tr,
        "bsdf": {
            "type": "diffuse",
            "reflectance": {"type": "rgb", "value": [0.18, 0.40, 0.76]},
        },
    }


def keep_only_hidden_parts(scene_dict: dict, part_ids: list[str] | None) -> None:
    """Keep only selected hidden_bike parts to concentrate hidden-geometry sampling."""
    if not part_ids:
        return
    keep = {f"hidden_bike_{part_id}" for part_id in part_ids}
    for key in list(scene_dict.keys()):
        if key.startswith("hidden_bike_") and key not in keep:
            del scene_dict[key]


def apply_vest_only_retro(scene_dict: dict, static: dict, frame: dict) -> None:
    """仅保留 reflective_vest 几何（目标过小，NLOS 信号通常很弱，仅供对比）。"""
    from retroreflective_bsdf import register_retroreflective_bsdf, retroreflective_bsdf_dict

    register_retroreflective_bsdf()

    for k in list(scene_dict.keys()):
        if k.startswith("hidden_bike"):
            del scene_dict[k]

    bike = frame["bike"]
    bike_pos = bike["pos"]
    bike_rot = bike.get("rot", [1.0, 0.0, 0.0, 0.0])
    bike_tr = rn.chrono_quat_to_transform(*bike_rot) if bike_rot else None

    vest = next(p for p in bike_model.get_bike_parts(static) if p["id"] == "reflective_vest")
    pos = bike_model.world_part_center(bike_pos, bike_rot, vest["offset"])
    color = vest.get("color", VEST_RETRO_COLOR)

    scene_dict["hidden_bike_reflective_vest"] = rn.make_box_dict(
        "hidden_bike_reflective_vest",
        pos,
        vest["size"],
        color,
        bike_tr,
        retroreflective_bsdf_dict(color),
    )


def render_one_pixel(
    static: dict,
    frame: dict,
    mitsuba_cfg: dict,
    nlos_cfg: dict,
    focus_wall: list[float],
    *,
    temporal_bins: int,
    start_opl: float,
    bin_width: float,
    spp: int,
    sensor_origin,
    vest_only: bool,
    target_parts: list[str] | None = None,
    material_mode: str = "retro",
) -> np.ndarray:
    """对单个墙面像素做 confocal NLOS 渲染，返回 512-bin 强度曲线。"""
    scene_dict = build_scene_dict_fixed(static, frame, mitsuba_cfg, nlos_cfg)
    if vest_only:
        apply_vest_only_retro(scene_dict, static, frame)
    elif material_mode == "simple_diffuse":
        apply_simple_diffuse_box(scene_dict, frame)
    elif material_mode == "diffuse":
        apply_official_diffuse(scene_dict, static)
        keep_only_hidden_parts(scene_dict, target_parts)
    else:
        apply_reflective_retro(scene_dict, static)
        keep_only_hidden_parts(scene_dict, target_parts)

    film = scene_dict["relay_wall"]["sensor"]["film"]
    film.update(
        width=1,
        height=1,
        temporal_bins=temporal_bins,
        start_opl=start_opl,
        bin_width_opl=bin_width,
    )
    scene_dict["relay_wall"]["sensor"]["sampler"]["sample_count"] = spp

    scene = mi.load_dict(scene_dict)
    relay = rn.find_shape(scene, "relay_wall")
    laser = rn.find_emitter(scene, "laser")
    focus_confocal_zup(relay, laser, focus_wall, sensor_origin)

    _, img_t = mi.render(scene, spp=spp)
    return np.clip(transient_curve(img_t)[:temporal_bins], 0, None)


def main():
    ap = argparse.ArgumentParser(description="NLOS confocal 三像素 H(t) 直方图")
    ap.add_argument("--input", default=str(Path(__file__).resolve().parent), help="含 static/ 与 frames/ 的根目录")
    ap.add_argument("--frame", default="frame_000000.json")
    ap.add_argument("--variant", default="cuda_ad_rgb")
    ap.add_argument("--spp", type=int, default=4096, help="每像素采样数")
    ap.add_argument("--temporal-bins", type=int, default=512)
    ap.add_argument("--start-opl", type=float, default=5.0, help="直方图起始光程 (m)")
    ap.add_argument("--bin-width-opl", type=float, default=0.02, help="每 bin 光程宽度 (m)")
    ap.add_argument("--scale", type=float, default=1e6, help="强度→光子数 Poisson 缩放")
    ap.add_argument("--output", default="outputs_vest_three_yz")
    ap.add_argument(
        "--vest-only",
        action="store_true",
        help="仅保留 reflective_vest 几何（通常信号很弱）",
    )
    args = ap.parse_args()

    # Mitsuba 变体必须在导入 retroreflective_bsdf 之前设置
    mi.set_variant(args.variant)
    import mitransient as mitr  # noqa: F401
    from retroreflective_bsdf import register_retroreflective_bsdf

    register_retroreflective_bsdf()

    root = Path(args.input)
    static = json.loads((root / "static" / "scene.json").read_text(encoding="utf-8"))
    frame = json.loads((root / "frames" / args.frame).read_text(encoding="utf-8"))
    mitsuba_cfg = dict(static.get("mitsuba", {}))
    nlos_cfg = {**rn.default_nlos_config(static), **static.get("nlos", {})}
    nlos_cfg.update(
        scan_type="confocal",
        include_bike=True,
        include_car=False,
        temporal_bins=args.temporal_bins,
        start_opl=args.start_opl,
        bin_width_opl=args.bin_width_opl,
        fixed_temporal_bins=True,
        filter_bounces=-1,
        film_width=128,
        film_height=128,
    )
    rn.ensure_nlos_max_depth(mitsuba_cfg, nlos_cfg)

    # 墙面 -X 面 x 坐标、自行车在墙上的参考高度
    box = next(b for b in static["static_boxes"] if b["id"] == "wall_south_e")
    face_x = float(box["pos"][0]) - float(box["size"][0]) * 0.5
    bike = frame["bike"]
    bike_y = float(bike["pos"][1])
    bike_z_top = float(bike["pos"][2]) + 0.5 * float(bike.get("size", [1.18, 0.62, 1.78])[2])

    pixels = default_wall_pixels(face_x, bike_y, bike_z_top)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    rw = rn.resolve_relay_wall(nlos_cfg, static["static_boxes"])
    sensor_origin = rn.resolve_device_origin(frame, nlos_cfg, rw["default_sensor_origin"])

    vest = next(p for p in bike_model.get_bike_parts(static) if p["id"] == "reflective_vest")
    vest_center = bike_model.world_part_center(bike["pos"], bike.get("rot"), vest["offset"])
    bike_center = bike["pos"]
    ref_point = vest_center if args.vest_only else bike_center

    if args.vest_only:
        print("geometry: reflective_vest only, BSDF=retroreflective")
    else:
        print("geometry: 14-part bike; retroreflective BSDF (vest yellow on all parts)")
    print(f"vest center (world): {vest_center}")
    print(f"ref point for expected OPL: {ref_point}")
    print(f"sensor_origin: {sensor_origin}")

    results = []

    for name, wall_pt in pixels:
        exp_opl = 2.0 * math.sqrt(sum((wall_pt[i] - ref_point[i]) ** 2 for i in range(3)))
        exp_bin = int(round((exp_opl - args.start_opl) / args.bin_width_opl))
        print(f"\n--- {name} wall={wall_pt}  expected_bin~{exp_bin} opl={exp_opl:.3f}m ---")

        intensity = render_one_pixel(
            static,
            frame,
            mitsuba_cfg,
            nlos_cfg,
            wall_pt,
            temporal_bins=args.temporal_bins,
            start_opl=args.start_opl,
            bin_width=args.bin_width_opl,
            spp=args.spp,
            sensor_origin=sensor_origin,
            vest_only=args.vest_only,
        )
        photons = np.random.default_rng(0).poisson(intensity * args.scale).astype(np.int64)
        peak = int(photons.argmax())
        print(
            f"  peak bin={peak} opl={args.start_opl + peak * args.bin_width_opl:.3f}  "
            f"photons={int(photons.sum())}"
        )

        tag = name.lower()
        np.save(out / f"{tag}_intensity.npy", intensity)
        np.save(out / f"{tag}_photons.npy", photons)
        bins = np.arange(len(photons))
        opl = args.start_opl + bins * args.bin_width_opl
        np.savetxt(
            out / f"{tag}_histogram.csv",
            np.column_stack([bins, opl, photons]),
            delimiter=",",
            header="bin_index,opl_m,photon_counts",
            comments="",
            fmt=["%d", "%.6f", "%d"],
        )
        results.append((name, wall_pt, photons, exp_bin))

    bins = np.arange(args.temporal_bins)
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, (name, wall_pt, photons, exp_bin) in zip(axes, results):
        ax.plot(bins, photons, lw=0.8)
        ax.axvline(exp_bin, color="r", ls="--", alpha=0.6, label=f"exp {exp_bin}")
        ax.set_title(f"{name}\n{wall_pt}")
        ax.set_xlabel("Bin")
        ax.set_ylabel("Photons")
        ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out / "three_pixel_histograms.png", dpi=200)
    plt.close(fig)
    print(f"\nSaved {out / 'three_pixel_histograms.png'}")


if __name__ == "__main__":
    main()
