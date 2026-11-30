#!/usr/bin/env python3
"""
NLOS (non-line-of-sight) transient rendering for Chrono crossroads export.

Follows mitransient NLOS tutorial:
  https://mitransient.readthedocs.io/en/latest/src/tutorials/nlos_tutorials.html

Architecture:
  - wall_sw: solid SW corner occluder
  - wall_south_e: south-road east-side wall; west face hosts nlos relay patch
  - relay_wall: vertical rectangle on wall_south_e west face for nlos_capture_meter
  - laser + sensor: on west-road car roof (per frame) or fixed south-road point
  - hidden_bike only by default when sensor is car-mounted (car hosts the devices)

Usage:
  python render_nlos_crossroads.py --input D:/crossroads_export_test --frame 0 --variant cuda_ad_rgb --spp 64
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

# Always load bike_model from this script's directory (not venv / cwd).
_CROSSROADS_DIR = Path(__file__).resolve().parent
if str(_CROSSROADS_DIR) not in sys.path:
    sys.path.insert(0, str(_CROSSROADS_DIR))


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def find_shape(scene, shape_id: str):
    for shape in scene.shapes():
        if shape.id() == shape_id:
            return shape
    raise KeyError(f"Shape not found: {shape_id}")


def find_emitter(scene, emitter_id: str):
    for emitter in scene.emitters():
        if emitter.id() == emitter_id:
            return emitter
    raise KeyError(f"Emitter not found: {emitter_id}")


def chrono_quat_to_transform(qw, qx, qy, qz):
    """Chrono quaternion [w,x,y,z] → Mitsuba Transform4f (rotation only).

    Do not use ScalarTransform4f(Quaternion): Mitsuba interprets that ctor incorrectly
    for our Chrono wxyz convention and produces a degenerate matrix.
    """
    import mitsuba as mi
    import numpy as np

    w, x, y, z = map(float, (qw, qx, qy, qz))
    R = np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )
    M = np.eye(4, dtype=np.float64)
    M[:3, :3] = R
    return mi.ScalarTransform4f(M)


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


from bike_model import (
    get_bike_parts,
    is_sphere_part,
    is_tube_part,
    is_wheel_part,
    sphere_radius,
    wheel_radius,
    world_part_center,
)


def make_wheel_dict(
    name: str,
    bike_pos,
    bike_rot,
    offset,
    radius: float,
    width: float,
    color,
    bsdf=None,
):
    """Cylinder wheel: axis along bike local Y, disc parallel to south relay wall (YZ)."""
    hub = world_part_center(bike_pos, bike_rot, offset)
    y_axis = chrono_quat_rotate_vector(bike_rot or [1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0])
    half = 0.5 * width
    p0 = [hub[i] - half * y_axis[i] for i in range(3)]
    p1 = [hub[i] + half * y_axis[i] for i in range(3)]
    if bsdf is None:
        bsdf = {"type": "diffuse", "reflectance": {"type": "rgb", "value": color}}
    return {
        "type": "cylinder",
        "id": name,
        "p0": p0,
        "p1": p1,
        "radius": float(radius),
        "bsdf": bsdf,
    }


def make_sphere_dict(name: str, center, radius: float, color, bsdf=None):
    import mitsuba as mi

    if bsdf is None:
        bsdf = {"type": "diffuse", "reflectance": {"type": "rgb", "value": color}}
    tr = mi.ScalarTransform4f.translate(mi.ScalarVector3f(*map(float, center)))
    tr = tr @ mi.ScalarTransform4f.scale(float(radius))
    return {
        "type": "sphere",
        "id": name,
        "to_world": tr,
        "bsdf": bsdf,
    }


def make_tube_dict(name: str, bike_pos, bike_rot, part: dict, color, bsdf=None):
    """Oriented box tube in bike local XZ (same as Chrono QuatFromAngleY(-atan2(dz,dx)))."""
    import mitsuba as mi
    import numpy as np

    a = np.asarray(part["a"], dtype=np.float64)
    b = np.asarray(part["b"], dtype=np.float64)
    mid = 0.5 * (a + b)
    d = b - a
    length = float(np.linalg.norm(d))
    if length < 1e-9:
        length = 1e-3
    thickness = float(part.get("thickness", part["size"][1]))
    section = float(part.get("section", part["size"][2]))
    alpha = float(np.arctan2(d[2], d[0]))

    if bsdf is None:
        bsdf = {"type": "diffuse", "reflectance": {"type": "rgb", "value": color}}

    bike_tr = chrono_quat_to_transform(*(bike_rot or [1.0, 0.0, 0.0, 0.0]))
    # Local: cube scaled to (L, th, sec), then yaw about Y, then bike pose, then world translate of mid via bike.
    world_mid = world_part_center(bike_pos, bike_rot, mid.tolist())
    tr = mi.ScalarTransform4f.translate(mi.ScalarVector3f(*map(float, world_mid)))
    tr = tr @ bike_tr
    tr = tr @ mi.ScalarTransform4f.rotate(axis=[0, 1, 0], angle=-alpha * 180.0 / np.pi)
    tr = tr @ mi.ScalarTransform4f.scale(
        mi.ScalarVector3f(0.5 * length, 0.5 * thickness, 0.5 * section)
    )
    return {"type": "cube", "id": name, "to_world": tr, "bsdf": bsdf}


def add_hidden_bike_parts(scene: dict, frame: dict, static: dict, prefix: str = "hidden_bike_") -> None:
    """Add multi-part bicycle matching InteractiveBicycle::BuildVisuals()."""
    bike = frame["bike"]
    bike_pos = bike["pos"]
    bike_rot = bike.get("rot", [1.0, 0.0, 0.0, 0.0])
    bike_tr = chrono_quat_to_transform(*bike_rot) if bike_rot else None
    use_detailed = static.get("dynamic_proxies", {}).get("bike_model", {}).get("use_detailed", True)

    if not use_detailed:
        dyn = static.get("dynamic_proxies", {})
        bike_cfg = dyn.get("bike", {"size": [1.20, 0.30, 1.28], "color": [0.95, 0.95, 0.95]})
        scene[f"{prefix.rstrip('_') or 'hidden_bike'}"] = make_box_dict(
            f"{prefix.rstrip('_') or 'hidden_bike'}",
            bike_pos,
            bike.get("size", bike_cfg["size"]),
            bike_cfg.get("color", [0.95, 0.95, 0.95]),
            bike_tr,
        )
        return

    for part in get_bike_parts(static):
        # Match solid_proxy cube: diffuse RGB from part color; ignore conductive "reflective".
        color = part.get("color", [0.95, 0.95, 0.95])
        bsdf = None  # make_* helpers default to diffuse(color)
        if is_wheel_part(part):
            scene[f"{prefix}{part['id']}"] = make_wheel_dict(
                f"{prefix}{part['id']}",
                bike_pos,
                bike_rot,
                part["offset"],
                wheel_radius(part),
                float(part.get("width", 0.10)),
                color,
                bsdf,
            )
            continue
        if is_tube_part(part):
            scene[f"{prefix}{part['id']}"] = make_tube_dict(
                f"{prefix}{part['id']}",
                bike_pos,
                bike_rot,
                part,
                color,
                bsdf,
            )
            continue
        pos = world_part_center(bike_pos, bike_rot, part["offset"])
        if is_sphere_part(part):
            scene[f"{prefix}{part['id']}"] = make_sphere_dict(
                f"{prefix}{part['id']}",
                pos,
                sphere_radius(part),
                color,
                bsdf,
            )
            continue
        scene[f"{prefix}{part['id']}"] = make_box_dict(
            f"{prefix}{part['id']}",
            pos,
            part["size"],
            color,
            bike_tr,
            bsdf,
        )


def make_bike_reflective_layer(name: str, bike_pos, bike_rot, layer_cfg):
    """Place a thin reflective cap on top of the bike proxy box."""
    import mitsuba as mi

    offset = layer_cfg.get("offset", [0.0, 0.0, 0.505])
    size = layer_cfg.get("size", [0.85, 0.40, 0.04])
    local = mi.ScalarVector3f(*map(float, offset))
    world_offset = bike_rot @ local if bike_rot is not None else local
    layer_pos = [bike_pos[i] + float(world_offset[i]) for i in range(3)]
    return make_box_dict(name, layer_pos, size, [0.92, 0.94, 0.98], bike_rot, make_reflective_bsdf())


def chrono_quat_rotate_vector(q, v) -> list[float]:
    """Rotate vector v by Chrono quaternion [w, x, y, z]."""
    qw, qx, qy, qz = map(float, q)
    vx, vy, vz = map(float, v)
    uvx = qy * vz - qz * vy
    uvy = qz * vx - qx * vz
    uvz = qx * vy - qy * vx
    uuvx = qy * uvz - qz * uvy
    uuvy = qz * uvx - qx * uvz
    uuvz = qx * uvy - qy * uvx
    return [
        vx + 2.0 * (qw * uvx + uuvx),
        vy + 2.0 * (qw * uvy + uuvy),
        vz + 2.0 * (qw * uvz + uuvz),
    ]


def device_origin_from_car(car: dict, offset) -> list[float]:
    """World position of a device mounted on the car chassis (Chrono X-forward, Z-up)."""
    pos = list(map(float, car["pos"]))
    rot = car.get("rot", [1.0, 0.0, 0.0, 0.0])
    local = chrono_quat_rotate_vector(rot, offset)
    return [pos[i] + local[i] for i in range(3)]


def resolve_device_origin(frame: dict, nlos_cfg: dict, fallback: list[float]) -> list[float]:
    mount = nlos_cfg.get("sensor_mount", "car")
    if mount == "car" and "car" in frame:
        offset = nlos_cfg.get("sensor_car_offset", [0.5, 0.0, 1.35])
        return device_origin_from_car(frame["car"], offset)
    return list(nlos_cfg.get("sensor_origin", fallback))


def resolve_relay_wall(nlos_cfg: dict, static_boxes: list) -> dict:
    """Place relay wall + default sensor/laser positions from a Chrono static box."""
    wall_id = nlos_cfg.get("relay_wall_id", "wall_south_e")
    box = next((b for b in static_boxes if b["id"] == wall_id), None)
    if box is None:
        raise KeyError(f"relay_wall_id '{wall_id}' not found in static_boxes")

    px, py, pz = map(float, box["pos"])
    sx, sy, sz = map(float, box["size"])

    sensor_offset = float(nlos_cfg.get("sensor_wall_offset", 2.5))
    relay_mode = nlos_cfg.get("relay_wall_mode", "wall")
    relay_span = float(nlos_cfg.get("relay_wall_span", 7.0))
    ground_z = float(nlos_cfg.get("relay_ground_z", 0.02))
    ground_offset = float(nlos_cfg.get("relay_ground_offset", 1.25))

    if relay_mode == "floor":
        # Horizontal relay patch on the road (legacy SW corner layout).
        inner_x = px + sx * 0.5
        inner_y = py + sy * 0.5
        center = [inner_x + ground_offset, inner_y - ground_offset, ground_z]
        rot_x = 0.0
        rot_y = 0.0
        face_width = relay_span
        face_height = relay_span
        normal = "+Z"
        default_sensor = [inner_x + sensor_offset, inner_y - sensor_offset, 1.5]
    else:
        relay_face = nlos_cfg.get("relay_wall_face", "-X")
        # Vertical relay: cover the entire Chrono wall face (sy x sz).
        face_width = sy
        face_height = sz
        if relay_face == "-X":
            face_x = px - sx * 0.5
            center = [face_x - 0.02, py, pz]
            # Normal must point west (-X) toward the car / sensor side (mitransient rectangle convention).
            rot_y = -90.0
            rot_x = 0.0
            normal = "-X"
            inner_x, inner_y = face_x, py
            default_sensor = [face_x - sensor_offset, py, pz]
        elif relay_face == "+X":
            face_x = px + sx * 0.5
            inner_x = face_x
            inner_y = py
            center = [face_x + 0.02, py, pz]
            rot_y = -90.0
            rot_x = 0.0
            normal = "+X"
            default_sensor = [face_x + sensor_offset, py, pz]
        else:
            inner_x = px + sx * 0.5
            inner_y = py + sy * 0.5
            center = [px, inner_y + 0.02, pz]
            rot_x = 90.0
            rot_y = 0.0
            normal = "+Y"
            default_sensor = [inner_x + sensor_offset, inner_y + sensor_offset, pz]

    return {
        "chrono_wall_id": wall_id,
        "relay_mode": relay_mode,
        "inner_corner": [inner_x, inner_y, pz],
        "center": center,
        "size": [face_width, face_height],
        "rotate_x_deg": rot_x,
        "rotate_y_deg": rot_y,
        "normal": normal,
        "default_sensor_origin": default_sensor,
    }


def focus_pixel_for_bike(nlos_cfg: dict, static: dict, frame: dict) -> list[int]:
    """Project bike retroreflective height onto south relay wall film (car-mounted laser aim)."""
    box = next(b for b in static["static_boxes"] if b["id"] == nlos_cfg.get("relay_wall_id", "wall_south_e"))
    px, py, pz = map(float, box["pos"])
    sx, sy, sz = map(float, box["size"])
    y_min, y_max = py - sy * 0.5, py + sy * 0.5
    z_min, z_max = pz - sz * 0.5, pz + sz * 0.5

    bike = frame.get("bike", {})
    bike_pos = bike.get("pos", [0, -7, 0.35])
    bike_rot = bike.get("rot", [1.0, 0.0, 0.0, 0.0])
    try:
        from bike_model import get_reference_part, world_part_center

        ref = get_reference_part(static)
        aim = world_part_center(bike_pos, bike_rot, ref["offset"])
        by, bz = float(aim[1]), float(aim[2])
    except Exception:
        by = float(bike_pos[1])
        bz = float(bike_pos[2])

    film_w = int(nlos_cfg.get("film_width", 64))
    film_h = int(nlos_cfg.get("film_height", 64))
    fx = int(round((by - y_min) / max(y_max - y_min, 1e-6) * (film_w - 1)))
    fy = int(round((bz - z_min) / max(z_max - z_min, 1e-6) * (film_h - 1)))
    return [max(0, min(film_w - 1, fx)), max(0, min(film_h - 1, fy))]


def resolve_focus_pixel(nlos_cfg: dict, static: dict, frame: dict) -> list[int]:
    if "focus_pixel" in nlos_cfg:
        return list(map(int, nlos_cfg["focus_pixel"]))
    if nlos_cfg.get("include_bike", True) and "bike" in frame:
        return focus_pixel_for_bike(nlos_cfg, static, frame)
    film_w = int(nlos_cfg.get("film_width", 64))
    film_h = int(nlos_cfg.get("film_height", 64))
    return [film_w // 2, film_h // 2]


def ensure_nlos_max_depth(mitsuba_cfg: dict, nlos_cfg: dict) -> None:
    """mitransient: need max_depth for full NLOS return (laser→relay→bike→relay→sensor = 4 segments)."""
    fb = int(nlos_cfg.get("filter_bounces", -1))
    # At least 6 interactions for 4-bounce hidden-object return (+ emitter/sensor margins).
    min_depth = 6 if nlos_cfg.get("include_bike", True) else 4
    if fb >= 0:
        min_depth = max(min_depth, fb + 2)
    cur = int(mitsuba_cfg.get("max_depth", min_depth))
    if cur < min_depth:
        mitsuba_cfg["max_depth"] = min_depth


def fixed_temporal_bins(nlos_cfg: dict) -> int:
    """Target time bins (512 for NLOS-LPP); honor fixed_temporal_bins / lpp_mode."""
    return int(nlos_cfg.get("temporal_bins", 512))


def apply_temporal_bin_policy(bins: int, nlos_cfg: dict) -> int:
    """Keep exactly temporal_bins when LPP/fixed mode is on."""
    if nlos_cfg.get("fixed_temporal_bins") or nlos_cfg.get("lpp_mode"):
        return fixed_temporal_bins(nlos_cfg)
    return bins


def align_opl_window_to_laser_bounce(lbo: float, nlos_cfg: dict) -> tuple[float, int]:
    """Return (start_opl, temporal_bins) aligned to mitransient laser_bounce_opl reference."""
    bins = fixed_temporal_bins(nlos_cfg)
    start = float(nlos_cfg.get("start_opl", 1.85))
    bin_width = float(nlos_cfg.get("bin_width_opl", 0.006))
    if not nlos_cfg.get("auto_start_opl", True):
        return start, bins

    lead_margin = float(nlos_cfg.get("opl_margin", 1.5))
    tail_margin = float(nlos_cfg.get("opl_tail_margin", 2.0))
    end = start + bins * bin_width
    if start <= lbo <= end - tail_margin * 0.5:
        return start, bins

    new_start = max(0.0, lbo - lead_margin)
    needed_span = (lbo + tail_margin) - new_start
    if nlos_cfg.get("fixed_temporal_bins") or nlos_cfg.get("lpp_mode"):
        # Keep bin count fixed; widen bins so the window covers lbo + tail (mitransient axis).
        min_bin_width = needed_span / max(bins, 1)
        if min_bin_width > bin_width:
            nlos_cfg["bin_width_opl"] = min_bin_width
        return new_start, bins
    new_bins = max(bins, int(np.ceil(needed_span / bin_width)))
    return new_start, apply_temporal_bin_policy(new_bins, nlos_cfg)


def estimate_bike_confocal_opl_range(static: dict, frame: dict, nlos_cfg: dict) -> tuple[float, float]:
    """Confocal round-trip OPL range (relay grid ↔ hidden bike), aligned with FBP synthesis."""
    from bike_model import combined_footprint_yz, get_bike_parts, sample_bike_surfaces

    bounds = relay_wall_chrono_bounds(static, nlos_cfg)
    bike = frame.get("bike", {})
    bike_pos = bike.get("pos", [0.0, -7.0, 0.35])
    bike_rot = bike.get("rot")
    face_x = bounds["face_x"]

    patch_grid, _ = build_fbp_patch_grid(static, frame, nlos_cfg)
    grid = np.stack(
        [patch_grid[..., 1], patch_grid[..., 2], face_x - patch_grid[..., 0]],
        axis=-1,
        dtype=np.float64,
    )

    y0, y1, z0, z1 = combined_footprint_yz(get_bike_parts(static), bike_pos, bike_rot)
    in_union = (
        (grid[..., 0] >= y0)
        & (grid[..., 0] <= y1)
        & (grid[..., 1] >= z0)
        & (grid[..., 1] <= z1)
    )

    opl_min = float("inf")
    opl_max = 0.0
    for p, _w in sample_bike_surfaces(static, bike_pos, bike_rot, n=5):
        ref = np.array([p[1], p[2], face_x - p[0]], dtype=np.float64)
        opl = 2.0 * np.linalg.norm(grid - ref.reshape(1, 1, 3), axis=-1)
        opl_min = min(opl_min, float(opl[in_union].min()) if in_union.any() else opl.min())
        opl_max = max(opl_max, float(opl.max()))
    return opl_min, opl_max


def estimate_full_nlos_bike_opl_range(static: dict, frame: dict, nlos_cfg: dict) -> tuple[float, float]:
    """World-space round-trip OPL for sensor→relay→bike→relay→sensor across confocal patch."""
    from bike_model import combined_footprint_yz, get_bike_parts, sample_bike_surfaces

    bike = frame.get("bike", {})
    bike_pos = bike.get("pos", [0.0, -7.0, 0.35])
    bike_rot = bike.get("rot")
    rw = resolve_relay_wall(nlos_cfg, static.get("static_boxes", []))
    sensor = np.array(
        resolve_device_origin(frame, nlos_cfg, rw["default_sensor_origin"]),
        dtype=np.float64,
    )

    patch_grid, _ = build_fbp_patch_grid(static, frame, nlos_cfg)
    y0, y1, z0, z1 = combined_footprint_yz(get_bike_parts(static), bike_pos, bike_rot)
    in_union = (
        (patch_grid[..., 1] >= y0)
        & (patch_grid[..., 1] <= y1)
        & (patch_grid[..., 2] >= z0)
        & (patch_grid[..., 2] <= z1)
    )
    relay_pts = patch_grid[in_union].reshape(-1, 3)
    if relay_pts.size == 0:
        relay_pts = patch_grid.reshape(-1, 3)
    if relay_pts.shape[0] > 512:
        idx = np.linspace(0, relay_pts.shape[0] - 1, 512, dtype=int)
        relay_pts = relay_pts[idx]

    bike_pts = np.array([p for p, _ in sample_bike_surfaces(static, bike_pos, bike_rot, n=5)], dtype=np.float64)
    d_sr = np.linalg.norm(relay_pts - sensor.reshape(1, 3), axis=1)
    opl_min = float("inf")
    opl_max = 0.0
    for bp in bike_pts:
        d_rb = np.linalg.norm(relay_pts - bp.reshape(1, 3), axis=1)
        seg = 2.0 * d_sr + 2.0 * d_rb
        opl_min = min(opl_min, float(seg.min()))
        opl_max = max(opl_max, float(seg.max()))
    if not np.isfinite(opl_min):
        opl_min, opl_max = 0.0, 0.0
    return opl_min, opl_max


def align_opl_window_to_full_nlos(opl_min: float, opl_max: float, nlos_cfg: dict) -> tuple[float, int]:
    """Transient film window covering mitransient world OPL of the hidden-bike return."""
    bins = fixed_temporal_bins(nlos_cfg)
    bin_width = float(nlos_cfg.get("bin_width_opl", 0.006))
    if not nlos_cfg.get("auto_start_opl", True):
        return float(nlos_cfg.get("start_opl", 1.85)), bins

    lead = float(nlos_cfg.get("opl_margin", 1.0))
    tail = float(nlos_cfg.get("opl_tail_margin", 1.5))
    start = max(0.0, opl_min - lead)
    needed_span = (opl_max + tail) - start
    needed_bins = int(np.ceil(needed_span / bin_width)) + 2
    if nlos_cfg.get("fixed_temporal_bins") or nlos_cfg.get("lpp_mode"):
        # Stretch bin width so fixed bin count still covers the full NLOS path.
        min_bin_width = needed_span / max(bins, 1)
        if min_bin_width > bin_width:
            nlos_cfg["bin_width_opl"] = min_bin_width
        return start, bins
    return start, apply_temporal_bin_policy(max(bins, needed_bins), nlos_cfg)


def align_opl_window_to_bike_confocal(opl_min: float, opl_max: float, nlos_cfg: dict) -> tuple[float, int]:
    """OPL film window covering hidden-bike confocal range (for FBP-compatible capture)."""
    bins = fixed_temporal_bins(nlos_cfg)
    bin_width = float(nlos_cfg.get("bin_width_opl", 0.006))
    if not nlos_cfg.get("auto_start_opl", True):
        return float(nlos_cfg.get("start_opl", 1.85)), bins

    lead = float(nlos_cfg.get("opl_margin", 1.0))
    tail = float(nlos_cfg.get("opl_tail_margin", 1.5))
    start = max(0.0, opl_min - lead)
    needed = int(np.ceil((opl_max + tail - start) / bin_width)) + 4
    return start, apply_temporal_bin_policy(max(bins, needed), nlos_cfg)


def estimate_laser_bounce_opl(static: dict, frame: dict, nlos_cfg: dict) -> float:
    """Geometric one-way sensor↔relay (matches mitransient laser_bounce_opl after focus)."""
    rw = resolve_relay_wall(nlos_cfg, static.get("static_boxes", []))
    box = next(b for b in static["static_boxes"] if b["id"] == nlos_cfg.get("relay_wall_id", "wall_south_e"))
    px, py, pz = map(float, box["pos"])
    sx, sy, sz = map(float, box["size"])
    face_x = px - sx * 0.5
    sensor = np.array(
        resolve_device_origin(frame, nlos_cfg, rw["default_sensor_origin"]),
        dtype=np.float64,
    )
    bike = frame.get("bike", {})
    bike_pos = bike.get("pos", [0.0, -7.0, 0.35])
    bike_rot = bike.get("rot", [1.0, 0.0, 0.0, 0.0])
    try:
        from bike_model import get_reference_part

        ref = get_reference_part(static)
        aim = np.array(world_part_center(bike_pos, bike_rot, ref["offset"]), dtype=np.float64)
    except Exception:
        aim = np.array(bike_pos, dtype=np.float64)
    relay_pt = np.array([face_x, aim[1], aim[2]], dtype=np.float64)
    return float(np.linalg.norm(sensor - relay_pt))


def resolve_auto_opl_window(
    static: dict, frame: dict, nlos_cfg: dict, lbo: float
) -> tuple[float, int, dict]:
    mode = nlos_cfg.get("auto_start_opl_mode", "bike_confocal")
    if not nlos_cfg.get("auto_start_opl", True):
        start = float(nlos_cfg.get("start_opl", 1.85))
        bins = int(nlos_cfg.get("temporal_bins", 512))
        return start, bins, {"mode": "manual", "laser_bounce_opl": lbo}

    if mode == "laser_bounce":
        start, bins = align_opl_window_to_laser_bounce(lbo, nlos_cfg)
        return start, bins, {"mode": mode, "laser_bounce_opl": lbo}

    if mode == "full_nlos_bike":
        # World 4-bounce OPL; mismatches mitransient transient film (laser_bounce axis) → use laser_bounce.
        opl_min, opl_max = estimate_full_nlos_bike_opl_range(static, frame, nlos_cfg)
        start, bins = align_opl_window_to_full_nlos(opl_min, opl_max, nlos_cfg)
        return start, bins, {
            "mode": mode,
            "laser_bounce_opl": lbo,
            "full_nlos_opl_min": opl_min,
            "full_nlos_opl_max": opl_max,
            "bin_width_opl": float(nlos_cfg.get("bin_width_opl", 0.006)),
        }

    opl_min, opl_max = estimate_bike_confocal_opl_range(static, frame, nlos_cfg)
    start, bins = align_opl_window_to_bike_confocal(opl_min, opl_max, nlos_cfg)
    return start, bins, {
        "mode": "bike_confocal",
        "laser_bounce_opl": lbo,
        "bike_opl_min": opl_min,
        "bike_opl_max": opl_max,
    }


def resolve_confocal_render_opl_window(
    static: dict, frame: dict, nlos_cfg: dict, lbo: float
) -> tuple[float, int, dict]:
    """Align Mitsuba transient film to mitransient laser_bounce_opl (not world 4-bounce OPL)."""
    nlos_cfg.setdefault("confocal_render_opl_mode", "laser_bounce")
    nlos_cfg["auto_start_opl_mode"] = nlos_cfg.get("confocal_render_opl_mode", "laser_bounce")
    return resolve_auto_opl_window(static, frame, nlos_cfg, lbo)


def resolve_confocal_fbp_opl_window(
    static: dict, frame: dict, nlos_cfg: dict,
) -> tuple[float, int, dict]:
    """FBP / HDF5 t_start axis aligned with synthetic confocal model."""
    cfg = dict(nlos_cfg)
    cfg["auto_start_opl_mode"] = "bike_confocal"
    return resolve_auto_opl_window(static, frame, cfg, 0.0)


def estimate_render_opl_peak(H: np.ndarray, start_opl: float, bin_width: float) -> float:
    curve = H.sum(axis=(1, 2)) if H.ndim == 3 else H
    if float(curve.sum()) <= 0.0:
        return start_opl
    return start_opl + float(curve.argmax()) * bin_width


def remap_H_render_to_confocal_opl(
    H_render: np.ndarray,
    *,
    start_render: float,
    start_confocal: float,
    render_opl_peak: float,
    confocal_opl_peak: float,
    confocal_bins: int,
    bin_width: float,
) -> np.ndarray:
    """Shift mitransient path-length axis to tal confocal round-trip OPL for FBP."""
    opl_offset = render_opl_peak - confocal_opl_peak
    H_out = np.zeros((confocal_bins, *H_render.shape[1:]), dtype=np.float32)
    for i in range(confocal_bins):
        opl_c = start_confocal + i * bin_width
        opl_r = opl_c + opl_offset
        j = int(round((opl_r - start_render) / bin_width))
        if 0 <= j < H_render.shape[0]:
            H_out[i] = H_render[j]
    return H_out


def relay_wall_chrono_bounds(static: dict, nlos_cfg: dict) -> dict:
    """South relay wall face geometry in Chrono coordinates."""
    box = next(b for b in static["static_boxes"] if b["id"] == nlos_cfg.get("relay_wall_id", "wall_south_e"))
    px, py, pz = map(float, box["pos"])
    sx, sy, sz = map(float, box["size"])
    face_x = px - sx * 0.5
    return {
        "face_x": face_x,
        "y_min": py - sy * 0.5,
        "y_max": py + sy * 0.5,
        "z_min": pz - sz * 0.5,
        "z_max": pz + sz * 0.5,
    }


def chrono_to_tal_points(xyz: np.ndarray, face_x: float) -> np.ndarray:
    """Chrono south-wall layout → tal relay coords (depth along +Z)."""
    out = np.empty_like(xyz, dtype=np.float32)
    out[..., 0] = xyz[..., 1]
    out[..., 1] = xyz[..., 2]
    out[..., 2] = face_x - xyz[..., 0]
    return out


def build_fbp_patch_grid(
    static: dict,
    frame: dict,
    nlos_cfg: dict,
    *,
    grid_size: int | None = None,
    patch_half_y: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Local square relay patch around the bike (Chrono XYZ), matching FBP reconstruct."""
    from bike_model import compute_relay_patch_bounds_yz

    bounds = relay_wall_chrono_bounds(static, nlos_cfg)
    bike = frame.get("bike", {})
    bike_pos = bike.get("pos", [0.0, -7.0, 0.35])
    bike_rot = bike.get("rot")

    gw = int(grid_size or nlos_cfg.get("film_width", 64))
    gh = int(grid_size or nlos_cfg.get("film_height", gw))
    half_y = float(patch_half_y if patch_half_y is not None else nlos_cfg.get("fbp_patch_half_y", 1.2))
    pad_y = float(nlos_cfg.get("fbp_patch_padding_y", 0.12))
    pad_z = float(nlos_cfg.get("fbp_patch_padding_z", 0.12))
    wall_inset = float(nlos_cfg.get("fbp_patch_wall_inset", 0.05))

    y0, y1, z0, z1 = compute_relay_patch_bounds_yz(
        static,
        bike_pos,
        bike_rot,
        patch_half_y=half_y,
        padding_y=pad_y,
        padding_z=pad_z,
        wall_y_bounds=(bounds["y_min"], bounds["y_max"]),
        wall_z_bounds=(bounds["z_min"], bounds["z_max"]),
        wall_inset=wall_inset,
    )
    ys = np.linspace(y0, y1, gw, dtype=np.float32)
    zs = np.linspace(z0, z1, gh, dtype=np.float32)
    yy, zz = np.meshgrid(ys, zs, indexing="ij")
    xx = np.full_like(yy, bounds["face_x"], dtype=np.float32)
    grid = np.stack([xx, yy, zz], axis=-1)
    normal = np.array([-1.0, 0.0, 0.0], dtype=np.float32)
    normals = np.broadcast_to(normal, grid.shape).copy()
    return grid, normals


def focus_laser_at_wall_point(relay_wall, laser, point_chrono: list[float]) -> float:
    """Confocal scan step: aim laser + nlos sensor at a relay-wall point (tal partial-render style)."""
    import mitsuba as mi
    import mitransient as mitr

    target = mi.ScalarPoint3f(*map(float, point_chrono))
    mitr.nlos.focus_emitter_at_relay_wall_3dpoint(target, relay_wall, laser)
    sensor_params = mi.traverse(relay_wall.sensor())
    return float(np.array(sensor_params["laser_bounce_opl"]).item())


def focus_laser_on_relay(relay_wall, laser, nlos_cfg: dict, static: dict, frame: dict) -> float:
    """Aim laser at relay focus pixel/3D point and return laser_bounce_opl."""
    import mitsuba as mi
    import mitransient as mitr

    focus = resolve_focus_pixel(nlos_cfg, static, frame)
    if isinstance(focus, (list, tuple)) and len(focus) == 2:
        pixel = mi.ScalarPoint2f(float(focus[0]), float(focus[1]))
        mitr.nlos.focus_emitter_at_relay_wall_pixel(pixel, relay_wall, laser)
        sensor_params = mi.traverse(relay_wall.sensor())
        target = sensor_params["laser_target"]
        emitter_params = mi.traverse(laser)
        origin = laser.world_transform().translation()
        emitter_params["to_world"] = mi.Transform4f().look_at(
            origin=origin, target=target, up=mi.Vector3f(0, 0, 1)
        )
        emitter_params.update()
    else:
        target = mi.ScalarPoint3f(*map(float, nlos_cfg.get("laser_target", [-2.5, -5.0, 0.02])))
        mitr.nlos.focus_emitter_at_relay_wall_3dpoint(target, relay_wall, laser)

    sensor_params = mi.traverse(relay_wall.sensor())
    return float(np.array(sensor_params["laser_bounce_opl"]).item())


def default_nlos_config(static: dict) -> dict:
    boxes = static.get("static_boxes", [])
    base = {
        "relay_wall_id": "wall_south_e",
        "relay_wall_mode": "wall",
        "relay_wall_face": "-X",
        "sensor_mount": "car",
        "sensor_car_offset": [0.5, 0.0, 1.35],
        "sensor_wall_offset": 2.5,
        "laser_fov": 0.25,
        "laser_irradiance": [200.0, 200.0, 200.0],
        "film_width": 128,
        "film_height": 128,
        "focus_pixel": [64, 64],
        "confocal_scene_refresh_every": 64,
        "filter_bounces": 2,
        "auto_start_opl": True,
        "auto_start_opl_mode": "bike_confocal",
        "confocal_render_opl_mode": "laser_bounce",
        "scan_type": "confocal",
        "account_first_and_last_bounces": False,
        "include_bike": True,
        "include_car": False,
        "start_opl": 1.85,
        "bin_width_opl": 0.006,
        "temporal_bins": 256,
        "fixed_temporal_bins": True,
        "lpp_mode": True,
    }
    try:
        resolved = resolve_relay_wall(base, boxes)
        if base.get("sensor_mount") != "car":
            base["sensor_origin"] = resolved["default_sensor_origin"]
            base["laser_origin"] = resolved["default_sensor_origin"]
    except KeyError:
        pass
    return base


def apply_confocal_quality_preset(nlos_cfg: dict, quality: str) -> tuple[dict, int, str]:
    """
    Tune confocal for wall-clock vs SNR.

    卡死主因是 64×64×4096 次 mi.render 的内存泄漏，不是 spp 本身。
    fast 预设：32×32 + 强激光 + filter_bounces=-1，总时间约为 64×256 的 1/8，SNR 仍高于 32×512 基线。
    """
    cfg = dict(nlos_cfg)
    presets = {
        "fast": {
            "film_width": 32,
            "film_height": 32,
            "filter_bounces": -1,
            "laser_irradiance": [1200.0, 1200.0, 1200.0],
            "confocal_scene_refresh_every": 128,
            "default_spp": 256,
            "note": "32×32, laser×6, bounce=-1, refresh/128 (~25–40 min)",
        },
        "balanced": {
            "film_width": 32,
            "film_height": 32,
            "filter_bounces": -1,
            "laser_irradiance": [800.0, 800.0, 800.0],
            "confocal_scene_refresh_every": 128,
            "default_spp": 384,
            "note": "32×32, laser×4, spp=384 (~45–60 min)",
        },
        "high": {
            "film_width": 256,
            "film_height": 256,
            "focus_pixel": [128, 128],
            "filter_bounces": -1,
            "laser_irradiance": [1200.0, 1200.0, 1200.0],
            "confocal_scene_refresh_every": 64,
            "default_spp": 256,
            "note": "256×256 full confocal scan, ~65536 renders (~1–3 days); use --resume",
        },
        "lpp": {
            "film_width": 256,
            "film_height": 256,
            "focus_pixel": [128, 128],
            "temporal_bins": 512,
            "fixed_temporal_bins": True,
            "lpp_mode": True,
            "filter_bounces": -1,
            "laser_irradiance": [1200.0, 1200.0, 1200.0],
            "confocal_scene_refresh_every": 64,
            "default_spp": 128,
            "note": "256×256×512 for NLOS-LPP, spp=128, RTX4090 ~5–7h; use --resume",
        },
        "lpp128": {
            "film_width": 128,
            "film_height": 128,
            "focus_pixel": [64, 64],
            "temporal_bins": 512,
            "fixed_temporal_bins": True,
            "lpp_mode": True,
            "filter_bounces": -1,
            "laser_irradiance": [1200.0, 1200.0, 1200.0],
            "confocal_render_opl_mode": "laser_bounce",
            "confocal_scene_refresh_every": 16,
            "confocal_checkpoint_every": 32,
            "confocal_chunk_size": 512,
            "default_spp": 128,
            "note": "128×128×512; laser_bounce OPL, refresh/16, ckpt/32, chunk/512 (re-run --resume)",
        },
        "mem32": {
            "film_width": 32,
            "film_height": 32,
            "focus_pixel": [16, 16],
            "temporal_bins": 32,
            "fixed_temporal_bins": True,
            "lpp_mode": False,
            "filter_bounces": -1,
            "laser_irradiance": [1200.0, 1200.0, 1200.0],
            "confocal_render_opl_mode": "laser_bounce",
            "confocal_scene_refresh_every": 64,
            "confocal_checkpoint_every": 64,
            "default_spp": 64,
            "note": "32×32×32 memory smoke test, spp=64 (~1024 renders)",
        },
        "confocal128x256": {
            "film_width": 128,
            "film_height": 128,
            "focus_pixel": [64, 64],
            "temporal_bins": 256,
            "fixed_temporal_bins": True,
            "lpp_mode": True,
            "filter_bounces": -1,
            "laser_irradiance": [1200.0, 1200.0, 1200.0],
            "confocal_render_opl_mode": "laser_bounce",
            "confocal_scene_refresh_every": 32,
            "confocal_checkpoint_every": 64,
            "default_spp": 128,
            "note": "128×128×256, spp=128, laser_bounce OPL (~16384 renders); use --resume",
        },
    }
    if quality not in presets:
        raise ValueError(f"quality must be one of {list(presets)}")
    preset = presets[quality]
    note = preset.pop("note")
    default_spp = preset.pop("default_spp")
    cfg.update(preset)
    return cfg, default_spp, note


def build_nlos_scene_dict(static: dict, frame: dict, mitsuba_cfg: dict, nlos_cfg: dict) -> dict:
    import mitsuba as mi

    film_w = int(nlos_cfg.get("film_width", mitsuba_cfg.get("film_width", 16)))
    film_h = int(nlos_cfg.get("film_height", mitsuba_cfg.get("film_height", 16)))
    temporal_bins = int(nlos_cfg.get("temporal_bins", mitsuba_cfg.get("temporal_bins", 300)))
    start_opl = float(nlos_cfg.get("start_opl", mitsuba_cfg.get("start_opl", 1.85)))
    bin_width_opl = float(nlos_cfg.get("bin_width_opl", mitsuba_cfg.get("bin_width_opl", 0.006)))

    relay_wall_id = nlos_cfg.get("relay_wall_id")
    resolved = None
    if relay_wall_id:
        resolved = resolve_relay_wall(nlos_cfg, static.get("static_boxes", []))
        relay_center = resolved["center"]
        relay_size = resolved["size"]
        rot_x = float(resolved["rotate_x_deg"])
        rot_y = float(resolved["rotate_y_deg"])
    else:
        relay_center = nlos_cfg.get("relay_wall_center", [-2.5, -5.0, 0.02])
        relay_size = nlos_cfg.get("relay_wall_size", [7.0, 7.0])
        rot_x = float(nlos_cfg.get("relay_wall_rotate_x_deg", 0.0))
        rot_y = float(nlos_cfg.get("relay_wall_rotate_y_deg", 0.0))

    relay_tr = mi.ScalarTransform4f.translate(mi.ScalarVector3f(*map(float, relay_center)))
    if rot_x:
        relay_tr = relay_tr @ mi.ScalarTransform4f.rotate(mi.ScalarVector3f(1, 0, 0), rot_x)
    if rot_y:
        relay_tr = relay_tr @ mi.ScalarTransform4f.rotate(mi.ScalarVector3f(0, 1, 0), rot_y)
    relay_tr = relay_tr @ mi.ScalarTransform4f.scale(
        mi.ScalarVector3f(relay_size[0] * 0.5, relay_size[1] * 0.5, 1.0)
    )

    default_sensor = resolved["default_sensor_origin"] if relay_wall_id else [-1.225, -6.225, 1.5]
    sensor_origin = resolve_device_origin(frame, nlos_cfg, default_sensor)
    laser_origin = list(nlos_cfg.get("laser_origin", sensor_origin))
    if nlos_cfg.get("sensor_mount", "car") == "car":
        laser_origin = sensor_origin
    laser_fov = float(nlos_cfg.get("laser_fov", 0.25))
    laser_irr = nlos_cfg.get("laser_irradiance", [200.0, 200.0, 200.0])

    scan_type = nlos_cfg.get("scan_type", "single")
    is_confocal = scan_type == "confocal"

    integrator = {
        "type": "transient_nlos_path",
        "max_depth": int(mitsuba_cfg.get("max_depth", 3)),
        "temporal_filter": "box",
        "nlos_laser_sampling": True,
        "nlos_hidden_geometry_sampling": True,
        "nlos_hidden_geometry_sampling_includes_relay_wall": False,
        "account_first_and_last_bounces": bool(nlos_cfg.get("account_first_and_last_bounces", False)),
        "capture_type": 1,
    }
    if nlos_cfg.get("filter_bounces", -1) >= 0:
        integrator["filter_bounces"] = int(nlos_cfg["filter_bounces"])

    sensor_dict = {
        "type": "nlos_capture_meter",
        "sensor_origin": sensor_origin,
        "film": {
            "type": "transient_hdr_film",
            "width": 1 if is_confocal else film_w,
            "height": 1 if is_confocal else film_h,
            "temporal_bins": temporal_bins,
            "start_opl": start_opl,
            "bin_width_opl": bin_width_opl,
            "rfilter": {"type": "box"},
        },
        "sampler": {
            "type": "independent",
            "sample_count": int(mitsuba_cfg.get("spp", 256)),
        },
    }
    if is_confocal:
        sensor_dict["original_film_width"] = film_w
        sensor_dict["original_film_height"] = film_h

    scene = {
        "type": "scene",
        "integrator": integrator,
        "relay_wall": {
            "type": "rectangle",
            "id": "relay_wall",
            "to_world": relay_tr,
            "bsdf": {
                "type": "diffuse",
                "reflectance": {"type": "rgb", "value": [0.38, 0.38, 0.40]},
            },
            "sensor": sensor_dict,
        },
        "laser": {
            "type": "projector",
            "id": "laser",
            "to_world": mi.ScalarTransform4f.translate(mi.ScalarVector3f(*map(float, laser_origin))),
            "irradiance": {"type": "rgb", "value": laser_irr},
            "fov": laser_fov,
        },
    }

    # Static world: walls + roads (roads were previously skipped; needed as dim ground).
    for box in static.get("static_boxes", []):
        scene[box["id"]] = make_box_dict(box["id"], box["pos"], box["size"], box["color"])

    dyn = static.get("dynamic_proxies", {})
    mount = nlos_cfg.get("sensor_mount", "car")
    include_car = nlos_cfg.get("include_car", mount != "car")
    if include_car and "car" in frame:
        car_cfg = dyn.get("car", {"size": [4.7, 1.85, 1.45], "color": [0.15, 0.25, 0.55]})
        car = frame["car"]
        car_rot = car.get("rot")
        car_tr = chrono_quat_to_transform(*car_rot) if car_rot else None
        scene["hidden_car"] = make_box_dict(
            "hidden_car",
            car["pos"],
            car.get("size", car_cfg["size"]),
            car_cfg.get("color", [0.85, 0.15, 0.12]),
            car_tr,
        )

    if nlos_cfg.get("include_bike", True) and "bike" in frame:
        add_hidden_bike_parts(scene, frame, static, prefix="hidden_bike_")

    return scene


def save_histogram_plots(transient: np.ndarray, out_dir: Path, frame_idx: int, bin_width_opl: float, start_opl: float):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping histogram plots")
        return

    if transient.ndim == 4:
        px = transient.shape[1] // 2
        py = transient.shape[0] // 2
        t_curve = transient[py, px, :, :].mean(axis=-1)
        global_curve = transient.mean(axis=(0, 1, 3))
        energy_map = transient.sum(axis=(2, 3))
        peak_idx = np.unravel_index(np.argmax(energy_map), energy_map.shape)
        peak_curve = transient[peak_idx[0], peak_idx[1], :, :].mean(axis=-1)
    elif transient.ndim == 3:
        peak_curve = None
        peak_idx = None
        px = transient.shape[1] // 2
        py = transient.shape[0] // 2
        t_curve = transient[py, px, :]
        global_curve = transient.mean(axis=(0, 1))
    else:
        print(f"Unexpected transient shape: {transient.shape}")
        return

    bins = np.arange(len(global_curve))
    opl_axis = start_opl + bins * bin_width_opl

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(opl_axis, t_curve, label="center")
    if peak_curve is not None:
        ax[0].plot(opl_axis, peak_curve, label=f"peak pixel {peak_idx}", alpha=0.8)
    ax[0].legend()
    ax[0].set_title(f"NLOS temporal curve (frame {frame_idx})")
    ax[0].set_xlabel("OPL (m)")
    ax[0].set_ylabel("energy")
    ax[1].plot(opl_axis, global_curve)
    ax[1].set_title("Spatial mean over relay wall")
    ax[1].set_xlabel("OPL (m)")
    ax[1].set_ylabel("energy")
    fig.tight_layout()
    fig.savefig(out_dir / f"nlos_histogram_{frame_idx:06d}.png", dpi=120)
    plt.close(fig)


def _transient_curve_from_render(img_transient) -> np.ndarray:
    tr = np.asarray(img_transient, dtype=np.float32)
    if tr.ndim == 4:
        tr = tr.sum(axis=-1)
    if tr.ndim == 3:
        return tr[0, 0, :]
    if tr.ndim == 2:
        return tr[0, :]
    if tr.ndim == 1:
        return tr
    raise ValueError(f"Unexpected confocal transient shape: {tr.shape}")


def render_confocal_patch_scan(
    scene,
    relay_wall,
    laser,
    static: dict,
    frame: dict,
    nlos_cfg: dict,
    film_w: int,
    film_h: int,
    temporal_bins: int,
    spp: int,
    max_positions: int | None = None,
    *,
    frame_out: Path | None = None,
    resume: bool = False,
    checkpoint_every: int = 128,
    scene_refresh_every: int = 256,
    chunk_size: int | None = None,
    scene_reload=None,
) -> np.ndarray:
    """Tal-style confocal scan: one 1×1 render per relay patch pixel (laser = sensor aim)."""
    import gc
    import mitsuba as mi

    patch_grid, _ = build_fbp_patch_grid(static, frame, nlos_cfg, grid_size=film_w)
    if patch_grid.shape[:2] != (film_w, film_h):
        raise ValueError(f"Patch grid {patch_grid.shape[:2]} != film {film_w}x{film_h}")

    grid_total = film_w * film_h
    total = min(grid_total, max_positions) if max_positions is not None else grid_total
    H = np.zeros((temporal_bins, film_w, film_h), dtype=np.float32)
    ckpt_path = frame_out / "confocal_checkpoint.npz" if frame_out is not None else None
    done = 0

    if resume and ckpt_path is not None and ckpt_path.is_file():
        ck = np.load(ckpt_path)
        if (
            int(ck["film_w"]) == film_w
            and int(ck["film_h"]) == film_h
            and int(ck["temporal_bins"]) == temporal_bins
            and int(ck["spp"]) == spp
        ):
            H = np.asarray(ck["H"], dtype=np.float32)
            done = int(ck["done"])
            print(f"  resumed confocal checkpoint: {done}/{total} from {ckpt_path.name}")
        else:
            print("  checkpoint grid/spp mismatch — starting fresh")

    initial_done = done

    log_every = max(1, min(64, total // 16))
    print(
        f"  confocal scan: {film_w}x{film_h} grid, "
        f"scanning {total}/{grid_total} positions, spp={spp}, bins={temporal_bins}"
    )

    for linear in range(done, total):
        ix = linear // film_h
        iy = linear % film_h
        pt = patch_grid[ix, iy].tolist()
        focus_laser_at_wall_point(relay_wall, laser, pt)
        _, img_transient = mi.render(scene, spp=spp)
        curve = _transient_curve_from_render(img_transient)
        n = min(len(curve), temporal_bins)
        H[:n, ix, iy] = curve[:n]
        pos = linear + 1
        if pos == 1 or pos == total or pos % log_every == 0:
            print(f"    confocal progress: {pos}/{total}  energy@{ix},{iy}={float(curve.sum()):.4g}")
        if ckpt_path is not None and (pos % checkpoint_every == 0 or pos == total):
            np.savez(
                ckpt_path,
                H=H,
                done=pos,
                film_w=film_w,
                film_h=film_h,
                temporal_bins=temporal_bins,
                spp=spp,
            )
        if scene_reload is not None and pos % scene_refresh_every == 0 and pos < total:
            del scene, relay_wall, laser
            gc.collect()
            scene, relay_wall, laser = scene_reload()
            gc.collect()
            print(f"    scene refreshed at {pos}/{total} (mitigate Mitsuba memory growth)")
        if chunk_size and pos > initial_done and (pos - initial_done) >= chunk_size:
            if ckpt_path is not None:
                np.savez(
                    ckpt_path,
                    H=H,
                    done=pos,
                    film_w=film_w,
                    film_h=film_h,
                    temporal_bins=temporal_bins,
                    spp=spp,
                )
            print(
                f"  chunk limit {chunk_size} reached at {pos}/{total}; "
                f"exit to reset process memory → re-run with --resume"
            )
            return H
    return H


def write_confocal_capture_hdf5(
    path: Path,
    H: np.ndarray,
    static: dict,
    frame: dict,
    nlos_cfg: dict,
    *,
    start_opl: float,
    bin_width_opl: float,
    render_meta: dict | None = None,
) -> None:
    """Write tal T_Sx_Sy HDF5 (same layout as tal render confocal pipeline)."""
    _TAL_ROOT = Path(__file__).resolve().parents[5] / "tal-0.20.0"
    if _TAL_ROOT.is_dir() and str(_TAL_ROOT) not in sys.path:
        sys.path.insert(0, str(_TAL_ROOT))

    from tal.enums import GridFormat, HFormat  # noqa: E402
    from tal.io.capture_data import NLOSCaptureData  # noqa: E402
    import tal.io  # noqa: E402

    fbp_start, fbp_bins, fbp_info = resolve_confocal_fbp_opl_window(static, frame, nlos_cfg)
    confocal_peak = 0.5 * (fbp_info["bike_opl_min"] + fbp_info["bike_opl_max"])
    render_start = float((render_meta or {}).get("render_start_opl", start_opl))
    render_peak = float((render_meta or {}).get("render_opl_peak", confocal_peak))
    H_fbp = remap_H_render_to_confocal_opl(
        H,
        start_render=render_start,
        start_confocal=fbp_start,
        render_opl_peak=render_peak,
        confocal_opl_peak=confocal_peak,
        confocal_bins=fbp_bins,
        bin_width=bin_width_opl,
    )

    bounds = relay_wall_chrono_bounds(static, nlos_cfg)
    face_x = bounds["face_x"]
    patch_grid, _ = build_fbp_patch_grid(static, frame, nlos_cfg, grid_size=H.shape[1])
    tal_grid = chrono_to_tal_points(patch_grid, face_x)
    tal_normals = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    sensor_normals = np.broadcast_to(tal_normals, tal_grid.shape).copy()

    default_sensor = resolve_relay_wall(nlos_cfg, static.get("static_boxes", []))["default_sensor_origin"]
    sensor_xyz = chrono_to_tal_points(
        np.array(resolve_device_origin(frame, nlos_cfg, default_sensor), dtype=np.float32).reshape(1, 3),
        face_x,
    ).reshape(3)

    bike = frame.get("bike", {})
    data = NLOSCaptureData()
    data.H = np.asarray(H_fbp, dtype=np.float32)
    data.H_format = HFormat.T_Sx_Sy
    data.sensor_xyz = sensor_xyz
    data.laser_xyz = sensor_xyz.copy()
    data.sensor_grid_xyz = tal_grid
    data.sensor_grid_normals = sensor_normals
    data.sensor_grid_format = GridFormat.X_Y_3
    data.laser_grid_xyz = tal_grid.copy()
    data.laser_grid_normals = sensor_normals.copy()
    data.laser_grid_format = GridFormat.X_Y_3
    data.delta_t = np.float32(bin_width_opl)
    data.t_start = np.float32(fbp_start)
    data.t_accounts_first_and_last_bounces = bool(nlos_cfg.get("account_first_and_last_bounces", False))
    data.scene_info = {
        "original_format": "crossroads_mitsuba_confocal",
        "scan_type": "confocal",
        "opl_remap": {
            "render_start_opl": render_start,
            "render_opl_peak": render_peak,
            "confocal_opl_peak": confocal_peak,
            "fbp_start_opl": fbp_start,
        },
        "relay_wall": {"face": "-X", "face_x": face_x, "depth_axis": "tal +Z (= face_x - chrono_X)"},
        "volume": {
            "center": list(map(float, bike.get("pos", [0.0, -7.0, 0.35]))),
            "size": list(map(float, bike.get("size", [1.1, 0.55, 1.05]))),
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tal.io.write_capture(str(path), data)
    print(
        f"  wrote confocal HDF5: {path}  H={data.H.shape}  t_start={fbp_start:.3f}  "
        f"(render peak {render_peak:.2f} m → confocal {confocal_peak:.2f} m)"
    )


def render_nlos_frame(
    static: dict,
    frame_path: Path,
    out_dir: Path,
    variant: str,
    spp_override: int | None,
    nlos_cfg: dict,
    max_positions: int | None = None,
    resume: bool = False,
):
    import mitsuba as mi

    mi.set_variant(variant)
    import mitransient as mitr  # noqa: F401

    frame = load_json(frame_path)
    mitsuba_cfg = static.get("mitsuba", {})
    spp = spp_override if spp_override is not None else int(mitsuba_cfg.get("spp", 256))
    bin_width_opl = float(nlos_cfg.get("bin_width_opl", mitsuba_cfg.get("bin_width_opl", 0.006)))
    start_opl = float(nlos_cfg.get("start_opl", mitsuba_cfg.get("start_opl", 1.85)))

    scene_dict = build_nlos_scene_dict(static, frame, mitsuba_cfg, nlos_cfg)
    scene = mi.load_dict(scene_dict)
    relay_wall = find_shape(scene, "relay_wall")
    laser = find_emitter(scene, "laser")

    scan_type = nlos_cfg.get("scan_type", "single")
    is_confocal = scan_type == "confocal"
    if not is_confocal:
        lbo = focus_laser_on_relay(relay_wall, laser, nlos_cfg, static, frame)

    render_cfg = dict(nlos_cfg)
    if is_confocal:
        lbo = focus_laser_on_relay(relay_wall, laser, nlos_cfg, static, frame)
        start_opl, temporal_bins, opl_info = resolve_confocal_render_opl_window(
            static, frame, render_cfg, lbo
        )
        fbp_start, fbp_bins, fbp_info = resolve_confocal_fbp_opl_window(static, frame, nlos_cfg)
        opl_info = {
            **opl_info,
            "fbp_start_opl": fbp_start,
            "fbp_bins": fbp_bins,
            "bike_opl_min": fbp_info.get("bike_opl_min"),
            "bike_opl_max": fbp_info.get("bike_opl_max"),
        }
        bin_width_opl = float(render_cfg.get("bin_width_opl", bin_width_opl))
    else:
        start_opl, temporal_bins, opl_info = resolve_auto_opl_window(static, frame, nlos_cfg, lbo)
    if is_confocal:
        print(
            f"  confocal OPL: render window start={start_opl:.3f} bins={temporal_bins}, "
            f"FBP t_start={opl_info.get('fbp_start_opl', 0):.3f}, "
            f"bike_opl=[{opl_info.get('bike_opl_min', 0):.2f}, {opl_info.get('bike_opl_max', 0):.2f}]"
        )
    if start_opl != float(nlos_cfg.get("start_opl", 1.85)) or temporal_bins != int(
        nlos_cfg.get("temporal_bins", 512)
    ):
        render_cfg["start_opl"] = start_opl
        render_cfg["temporal_bins"] = temporal_bins
        scene_dict = build_nlos_scene_dict(static, frame, mitsuba_cfg, render_cfg)
        scene = mi.load_dict(scene_dict)
        relay_wall = find_shape(scene, "relay_wall")
        laser = find_emitter(scene, "laser")
        if not is_confocal:
            lbo = focus_laser_on_relay(relay_wall, laser, render_cfg, static, frame)
        if is_confocal or opl_info.get("mode") == "bike_confocal":
            print(
                f"  auto OPL ({'confocal render' if is_confocal else 'bike confocal'}): "
                f"start_opl={start_opl:.3f}, bins={temporal_bins}, "
                f"bike_opl=[{opl_info.get('bike_opl_min', 0):.2f}, {opl_info.get('bike_opl_max', 0):.2f}]"
                + (f", fbp_start={opl_info.get('fbp_start_opl', 0):.3f}" if is_confocal else "")
            )
        elif not is_confocal:
            print(f"  auto OPL window: start_opl={start_opl:.3f}, bins={temporal_bins}, laser_bounce_opl={lbo:.3f}")

    frame_idx = int(frame.get("frame", 0))
    frame_out = out_dir / f"nlos_frame_{frame_idx:06d}"
    frame_out.mkdir(parents=True, exist_ok=True)

    film_w = int(render_cfg.get("film_width", 64))
    film_h = int(render_cfg.get("film_height", film_w))

    if is_confocal:
        scene_dict_frozen = None

        def reload_scene():
            nonlocal scene_dict_frozen
            if scene_dict_frozen is None:
                scene_dict_frozen = build_nlos_scene_dict(static, frame, mitsuba_cfg, render_cfg)
            s = mi.load_dict(scene_dict_frozen)
            return s, find_shape(s, "relay_wall"), find_emitter(s, "laser")

        H_confocal = render_confocal_patch_scan(
            scene, relay_wall, laser, static, frame, render_cfg,
            film_w, film_h, temporal_bins, spp, max_positions=max_positions,
            frame_out=frame_out, resume=resume, scene_reload=reload_scene,
            scene_refresh_every=int(render_cfg.get("confocal_scene_refresh_every", 256)),
            checkpoint_every=int(render_cfg.get("confocal_checkpoint_every", 128)),
            chunk_size=int(render_cfg["confocal_chunk_size"])
            if render_cfg.get("confocal_chunk_size")
            else None,
        )
        if int(H_confocal.shape[1]) * int(H_confocal.shape[2]) > 0:
            ckpt_path = frame_out / "confocal_checkpoint.npz"
            if ckpt_path.is_file():
                ck = np.load(ckpt_path)
                scanned = int(ck["done"])
                grid_total = film_w * film_h
                if scanned < grid_total:
                    print(
                        f"  partial confocal scan {scanned}/{grid_total}; "
                        f"re-run with --resume to continue"
                    )
                    return
        transient_np = np.transpose(H_confocal, (2, 1, 0))
        render_peak = estimate_render_opl_peak(H_confocal, start_opl, bin_width_opl)
        np.save(frame_out / "steady.npy", np.zeros(1, dtype=np.float32))
        render_meta = {
            "render_start_opl": start_opl,
            "render_opl_peak": render_peak,
        }
        write_confocal_capture_hdf5(
            frame_out / "capture_confocal.hdf5",
            H_confocal,
            static,
            frame,
            render_cfg,
            start_opl=start_opl,
            bin_width_opl=bin_width_opl,
            render_meta=render_meta,
        )
    else:
        lbo = focus_laser_on_relay(relay_wall, laser, render_cfg, static, frame)
        img_steady, img_transient = mi.render(scene, spp=spp)
        steady_np = np.array(img_steady)
        transient_np = np.array(img_transient)
        np.save(frame_out / "steady.npy", steady_np)
        try:
            mi.util.write_bitmap(str(frame_out / "steady.png"), img_steady)
        except Exception as exc:
            print(f"Warning: could not write steady.png: {exc}")

    np.save(frame_out / "transient.npy", transient_np)

    save_histogram_plots(transient_np, frame_out, frame_idx, bin_width_opl, start_opl)
    meta = {
        "frame": frame_idx,
        "scan_type": scan_type,
        "start_opl": start_opl,
        "bin_width_opl": bin_width_opl,
        "temporal_bins": int(transient_np.shape[-1] if transient_np.ndim >= 3 else temporal_bins),
        "film_width": film_w,
        "film_height": film_h,
        "confocal_positions_scanned": int(
            min(film_w * film_h, max_positions) if max_positions else film_w * film_h
        ),
        "filter_bounces": int(render_cfg.get("filter_bounces", -1)),
        "laser_bounce_opl": float(lbo),
        "auto_start_opl_mode": opl_info.get("mode", "manual"),
        "render_start_opl": start_opl,
    }
    if is_confocal:
        meta["fbp_start_opl"] = float(opl_info.get("fbp_start_opl", start_opl))
        meta["render_opl_peak"] = float(render_peak)
        if "full_nlos_opl_min" in opl_info:
            meta["full_nlos_opl_min"] = float(opl_info["full_nlos_opl_min"])
            meta["full_nlos_opl_max"] = float(opl_info["full_nlos_opl_max"])
    if "bike_opl_min" in opl_info:
        meta["bike_opl_min"] = float(opl_info["bike_opl_min"])
        meta["bike_opl_max"] = float(opl_info["bike_opl_max"])
    (frame_out / "render_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    total = float(transient_np.sum())
    peak_bin = int(transient_np.sum(axis=(0, 1, 3)).argmax()) if transient_np.ndim == 4 else 0
    print(
        f"NLOS frame {frame_idx}: energy sum={total:.4g}, peak bin={peak_bin} "
        f"(OPL~={start_opl + peak_bin * bin_width_opl:.3f} m) -> {frame_out}"
    )


def main():
    parser = argparse.ArgumentParser(description="NLOS transient render for Chrono crossroads export")
    parser.add_argument("--input", required=True, help="Export root from demo_VEH_Crossroads --export")
    parser.add_argument("--output", default=None, help="Output dir (default: <input>/mitsuba_nlos)")
    parser.add_argument("--frame", type=int, default=-1, help="Single frame index (-1 = all)")
    parser.add_argument("--variant", default=None, help="cuda_ad_rgb or llvm_ad_rgb")
    parser.add_argument("--spp", type=int, default=None, help="Samples per pixel")
    parser.add_argument(
        "--film-size",
        type=int,
        default=None,
        help="Confocal grid width/height (e.g. 32 → 32×32 scan)",
    )
    parser.add_argument(
        "--temporal-bins",
        type=int,
        default=None,
        help="Override temporal bins (e.g. 64 for memory test)",
    )
    parser.add_argument(
        "--render-opl-mode",
        choices=("full_nlos_bike", "laser_bounce", "bike_confocal"),
        default=None,
        help="Confocal transient film OPL alignment (default: laser_bounce; do not use full_nlos_bike for confocal)",
    )
    parser.add_argument(
        "--bin-width-opl",
        type=float,
        default=None,
        help="Override OPL bin width in metres (e.g. 0.2 for coarse 16-bin windows)",
    )
    parser.add_argument(
        "--max-positions",
        type=int,
        default=None,
        help="Confocal scan cap (e.g. 1024); default scans full film_width×film_height grid",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume confocal scan from confocal_checkpoint.npz in the frame output dir",
    )
    parser.add_argument(
        "--quality",
        choices=("fast", "balanced", "high", "lpp", "lpp128", "mem32", "confocal128x256"),
        default=None,
        help="Confocal preset: confocal128x256 (128×128×256 spp128), mem32, lpp, lpp128, fast, balanced, high",
    )
    args = parser.parse_args()

    root = Path(args.input)
    static_path = root / "static" / "scene.json"
    frames_dir = root / "frames"

    if not static_path.is_file():
        print(f"Missing {static_path}. Run Chrono export first.", file=sys.stderr)
        sys.exit(1)
    if not frames_dir.is_dir():
        print(f"Missing {frames_dir}.", file=sys.stderr)
        sys.exit(1)

    static = load_json(static_path)
    mitsuba_cfg = static.get("mitsuba", {})
    nlos_cfg = {**default_nlos_config(static), **static.get("nlos", {})}
    if nlos_cfg.get("sensor_mount", "car") == "car":
        nlos_cfg.setdefault("include_car", False)
        nlos_cfg.pop("sensor_origin", None)
        nlos_cfg.pop("laser_origin", None)
    if nlos_cfg.get("relay_wall_id"):
        for key in (
            "relay_wall_center",
            "relay_wall_size",
            "relay_wall_rotate_x_deg",
            "relay_wall_rotate_y_deg",
        ):
            nlos_cfg.pop(key, None)
        rw = resolve_relay_wall(nlos_cfg, static.get("static_boxes", []))
        if nlos_cfg.get("sensor_mount") != "car":
            nlos_cfg.setdefault("sensor_origin", rw["default_sensor_origin"])
            nlos_cfg.setdefault("laser_origin", rw["default_sensor_origin"])
    nlos_cfg.setdefault("include_bike", True)
    ensure_nlos_max_depth(mitsuba_cfg, nlos_cfg)
    if args.quality:
        nlos_cfg, preset_spp, quality_note = apply_confocal_quality_preset(nlos_cfg, args.quality)
        if args.spp is None:
            args.spp = preset_spp
        print(f"  quality preset:    {args.quality} ({quality_note})")
    if args.film_size is not None:
        nlos_cfg["film_width"] = int(args.film_size)
        nlos_cfg["film_height"] = int(args.film_size)
        half = max(0, int(args.film_size) // 2)
        nlos_cfg["focus_pixel"] = [half, half]
    if args.temporal_bins is not None:
        nlos_cfg["temporal_bins"] = int(args.temporal_bins)
        nlos_cfg["fixed_temporal_bins"] = True
        nlos_cfg["lpp_mode"] = False
    if args.render_opl_mode is not None:
        nlos_cfg["confocal_render_opl_mode"] = args.render_opl_mode
    if args.bin_width_opl is not None:
        nlos_cfg["bin_width_opl"] = float(args.bin_width_opl)
    if args.spp is not None:
        mitsuba_cfg = dict(mitsuba_cfg)
        mitsuba_cfg["spp"] = int(args.spp)

    static_render = dict(static)
    static_render["mitsuba"] = mitsuba_cfg

    variant = args.variant or mitsuba_cfg.get("variant", "cuda_ad_rgb")
    out_dir = Path(args.output) if args.output else (root / "mitsuba_nlos")
    out_dir.mkdir(parents=True, exist_ok=True)

    frame_files = sorted(frames_dir.glob("frame_*.json"))
    if args.frame >= 0:
        frame_files = [frames_dir / f"frame_{args.frame:06d}.json"]
        if not frame_files[0].is_file():
            print(f"Frame not found: {frame_files[0]}", file=sys.stderr)
            sys.exit(1)

    print("NLOS render setup:")
    wall_id = nlos_cfg.get("relay_wall_id")
    if wall_id:
        try:
            rw = resolve_relay_wall(nlos_cfg, static.get("static_boxes", []))
            print(f"  relay wall (Chrono): {wall_id}  mode={rw.get('relay_mode')} normal={rw['normal']}")
            print(f"  solid wall kept:     yes (wall_sw + wall_south_e boxes)")
            print(f"  inner corner:        {rw['inner_corner']}")
            print(f"  relay center/size:   {rw['center']} / {rw['size']}")
        except KeyError as exc:
            print(f"  relay wall:          {wall_id} ({exc})")
    mount = nlos_cfg.get("sensor_mount", "car")
    print(f"  sensor mount:        {mount}")
    if mount == "car":
        print(f"  sensor car offset:   {nlos_cfg.get('sensor_car_offset', [0.5, 0.0, 1.35])}")
    else:
        print(f"  sensor origin:       {nlos_cfg.get('sensor_origin')}")
    print(f"  include_car:         {nlos_cfg.get('include_car', mount != 'car')}")
    print(f"  include_bike:        {nlos_cfg.get('include_bike', True)}")
    print(f"  filter_bounces:      {nlos_cfg.get('filter_bounces', -1)}")
    print(f"  scan_type:           {nlos_cfg.get('scan_type', 'single')}")
    if nlos_cfg.get("scan_type") == "confocal":
        print(f"  confocal_render_opl: {nlos_cfg.get('confocal_render_opl_mode', 'laser_bounce')}")
    print(f"  start_opl/bin_width: {nlos_cfg.get('start_opl', 1.85)}/{nlos_cfg.get('bin_width_opl', 0.006)}")
    print(f"  film grid:           {nlos_cfg.get('film_width')}×{nlos_cfg.get('film_height')}")
    print(f"  temporal_bins:       {nlos_cfg.get('temporal_bins')}")
    print(f"  spp:                 {args.spp if args.spp is not None else mitsuba_cfg.get('spp', 256)}")
    print(f"  variant:             {variant}")

    for frame_path in frame_files:
        render_nlos_frame(
            static_render, frame_path, out_dir, variant, args.spp, nlos_cfg,
            args.max_positions, args.resume,
        )

    print(f"Done. NLOS results in {out_dir}")


if __name__ == "__main__":
    main()
