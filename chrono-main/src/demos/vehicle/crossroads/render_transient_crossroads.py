#!/usr/bin/env python3
"""
Render transient histograms from Chrono crossroads export.

Usage:
  python render_transient_crossroads.py --input D:/crossroads_export
  python render_transient_crossroads.py --input D:/crossroads_export --frame 0
  python render_transient_crossroads.py --input D:/crossroads_export --variant cuda_ad_rgb
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def chrono_quat_to_transform(qw, qx, qy, qz):
    import mitsuba as mi

    quat = mi.ScalarQuaternion4f(float(qw), float(qx), float(qy), float(qz))
    return mi.ScalarTransform4f(quat)


def make_reflective_bsdf():
    """Strong specular reflector for vest / torso front / hub (Mitsuba roughconductor)."""
    return {
        "type": "roughconductor",
        "material": "Al",
        "alpha": 0.0002,
    }


def make_box_dict(name: str, pos, size, color, rot=None, bsdf=None):
    import mitsuba as mi

    sx, sy, sz = size
    tr = mi.ScalarTransform4f.translate(mi.ScalarVector3f(*map(float, pos)))
    if rot is not None:
        tr = tr @ rot
    tr = tr @ mi.ScalarTransform4f.scale(mi.ScalarVector3f(sx * 0.5, sy * 0.5, sz * 0.5))
    if bsdf is None:
        bsdf = {
            "type": "diffuse",
            "reflectance": {"type": "rgb", "value": color},
        }
    return {
        "type": "cube",
        "id": name,
        "to_world": tr,
        "bsdf": bsdf,
    }


def make_bike_reflective_layer(name: str, bike_pos, bike_rot, layer_cfg):
    """Place a thin reflective cap on top of the bike proxy box."""
    import mitsuba as mi

    offset = layer_cfg.get("offset", [0.0, 0.0, 0.505])
    size = layer_cfg.get("size", [0.85, 0.40, 0.04])
    local = mi.ScalarVector3f(*map(float, offset))
    world_offset = bike_rot @ local if bike_rot is not None else local
    layer_pos = [bike_pos[i] + float(world_offset[i]) for i in range(3)]
    return make_box_dict(name, layer_pos, size, [0.92, 0.94, 0.98], bike_rot, make_reflective_bsdf())


def build_scene_dict(static: dict, frame: dict, mitsuba_cfg: dict) -> dict:
    import mitsuba as mi

    cam = frame["camera"]
    origin = mi.ScalarVector3f(*map(float, cam["origin"]))
    target = mi.ScalarVector3f(*map(float, cam["target"]))
    up = mi.ScalarVector3f(*map(float, cam["up"]))
    fov = float(cam.get("fov", mitsuba_cfg.get("fov", 60.0)))

    scene = {
        "type": "scene",
        "integrator": {
            "type": "transient_path",
            "max_depth": int(mitsuba_cfg.get("max_depth", 3)),
        },
        "sensor": {
            "type": "perspective",
            "fov": fov,
            "to_world": mi.ScalarTransform4f.look_at(origin, target, up),
            "film": {
                "type": "transient_hdr_film",
                "width": int(mitsuba_cfg.get("film_width", 256)),
                "height": int(mitsuba_cfg.get("film_height", 256)),
                "temporal_bins": int(mitsuba_cfg.get("temporal_bins", 200)),
                "start_opl": float(mitsuba_cfg.get("start_opl", 0.0)),
                "bin_width_opl": float(mitsuba_cfg.get("bin_width_opl", 0.08)),
                "rfilter": {"type": "box"},
            },
            "sampler": {
                "type": "independent",
                "sample_count": int(mitsuba_cfg.get("spp", 256)),
            },
        },
        "sun": {
            "type": "directional",
            "irradiance": {"type": "rgb", "value": [2.5, 2.5, 2.4]},
            "to_world": mi.ScalarTransform4f.rotate(
                mi.ScalarVector3f(1, 0, 0), 55
            )
            @ mi.ScalarTransform4f.rotate(mi.ScalarVector3f(0, 0, 1), 35),
        },
        "sky": {
            "type": "constant",
            "radiance": {"type": "rgb", "value": [0.35, 0.38, 0.42]},
        },
    }

    for box in static.get("static_boxes", []):
        scene[box["id"]] = make_box_dict(
            box["id"], box["pos"], box["size"], box["color"]
        )

    dyn = static.get("dynamic_proxies", {})
    car_cfg = dyn.get("car", {"size": [4.7, 1.85, 1.45], "color": [0.15, 0.25, 0.55]})

    car = frame["car"]
    car_rot = car.get("rot")
    car_tr = chrono_quat_to_transform(*car_rot) if car_rot else None
    scene["car"] = make_box_dict(
        "car",
        car["pos"],
        car.get("size", car_cfg["size"]),
        car_cfg["color"],
        car_tr,
    )

    from render_nlos_crossroads import add_hidden_bike_parts

    add_hidden_bike_parts(scene, frame, static, prefix="bike_")

    return scene


def save_histogram_plots(transient: np.ndarray, out_dir: Path, frame_idx: int, center_pixel: tuple[int, int] | None):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping histogram plots")
        return

    # transient: (H, W, T, C) or similar
    if transient.ndim == 4:
        t_curve = transient[center_pixel[1], center_pixel[0], :, :].mean(axis=-1)
        global_curve = transient.mean(axis=(0, 1, 3))
    elif transient.ndim == 3:
        t_curve = transient[center_pixel[1], center_pixel[0], :]
        global_curve = transient.mean(axis=(0, 1))
    else:
        print(f"Unexpected transient shape: {transient.shape}")
        return

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(t_curve)
    ax[0].set_title(f"Center pixel histogram (frame {frame_idx})")
    ax[0].set_xlabel("temporal bin")
    ax[0].set_ylabel("energy")

    ax[1].plot(global_curve)
    ax[1].set_title("Global mean histogram")
    ax[1].set_xlabel("temporal bin")
    ax[1].set_ylabel("energy")

    fig.tight_layout()
    fig.savefig(out_dir / f"histogram_{frame_idx:06d}.png", dpi=120)
    plt.close(fig)


def render_frame(static: dict, frame_path: Path, out_dir: Path, variant: str, spp_override: int | None):
    import mitsuba as mi

    mi.set_variant(variant)
    import mitransient as mitr  # noqa: F401  - must be after set_variant

    frame = load_json(frame_path)
    mitsuba_cfg = static.get("mitsuba", {})
    spp = spp_override if spp_override is not None else int(mitsuba_cfg.get("spp", 256))

    scene_dict = build_scene_dict(static, frame, mitsuba_cfg)
    scene = mi.load_dict(scene_dict)

    img_steady, img_transient = mi.render(scene, spp=spp)

    frame_idx = int(frame.get("frame", 0))
    frame_out = out_dir / f"frame_{frame_idx:06d}"
    frame_out.mkdir(parents=True, exist_ok=True)

    steady_np = np.array(img_steady)
    transient_np = np.array(img_transient)

    np.save(frame_out / "steady.npy", steady_np)
    np.save(frame_out / "transient.npy", transient_np)

    # Tonemapped steady preview
    try:
        mi.util.write_bitmap(str(frame_out / "steady.png"), img_steady)
    except Exception as exc:
        print(f"Warning: could not write steady.png: {exc}")

    h, w = steady_np.shape[0], steady_np.shape[1]
    center = (w // 2, h // 2)
    save_histogram_plots(transient_np, frame_out, frame_idx, center)

    print(
        f"Rendered frame {frame_idx}: steady {steady_np.shape}, transient {transient_np.shape} -> {frame_out}"
    )


def main():
    parser = argparse.ArgumentParser(description="Mitsuba transient render for Chrono crossroads export")
    parser.add_argument("--input", required=True, help="Export root written by demo_VEH_Crossroads --export")
    parser.add_argument("--output", default=None, help="Render output directory (default: <input>/mitsuba)")
    parser.add_argument("--frame", type=int, default=-1, help="Render a single frame index (-1 = all)")
    parser.add_argument("--variant", default=None, help="Mitsuba variant, e.g. llvm_ad_rgb or cuda_ad_rgb")
    parser.add_argument("--spp", type=int, default=None, help="Override samples per pixel")
    args = parser.parse_args()

    root = Path(args.input)
    static_path = root / "static" / "scene.json"
    frames_dir = root / "frames"

    if not static_path.is_file():
        print(f"Missing {static_path}. Run demo with --export first.", file=sys.stderr)
        sys.exit(1)
    if not frames_dir.is_dir():
        print(f"Missing {frames_dir}.", file=sys.stderr)
        sys.exit(1)

    static = load_json(static_path)
    mitsuba_cfg = static.get("mitsuba", {})
    variant = args.variant or mitsuba_cfg.get("variant", "cuda_ad_rgb")

    out_dir = Path(args.output) if args.output else (root / "mitsuba")
    out_dir.mkdir(parents=True, exist_ok=True)

    frame_files = sorted(frames_dir.glob("frame_*.json"))
    if not frame_files:
        print(f"No frame JSON files in {frames_dir}", file=sys.stderr)
        sys.exit(1)

    if args.frame >= 0:
        frame_files = [frames_dir / f"frame_{args.frame:06d}.json"]
        if not frame_files[0].is_file():
            print(f"Frame not found: {frame_files[0]}", file=sys.stderr)
            sys.exit(1)

    for frame_path in frame_files:
        render_frame(static, frame_path, out_dir, variant, args.spp)

    print(f"Done. Results in {out_dir}")


if __name__ == "__main__":
    main()
