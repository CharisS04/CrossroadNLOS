"""
Multi-part bicycle + rider for Mitsuba / NLOS.

Synced with demo_VEH_Crossroads.cpp InteractiveBicycle::BuildVisuals().
Material default for NLOS: retroreflective (path-returning); color RGB (0.95, 0.95, 0.95).
Anchor: bike.pos at hub height; X forward, Y left, Z up.
Frame yaw is typically π/2+5° so the bike plane is ~5° to the south relay wall (YZ), not parallel.
"""

from __future__ import annotations

from typing import Any

import numpy as np

# Synced with Chrono BuildVisuals（轮加粗加大，便于 NLOS energy 上看出两个圆斑）
WHEEL_OUTER_RADIUS = 0.35
WHEEL_TIRE_WIDTH = 0.25
FRAME_THICKNESS = 0.10
FRAME_SECTION = 0.04
SOLID_DIFFUSE_REFLECTANCE = [0.95, 0.95, 0.95]

_REAR = [-0.30, 0.0, 0.0]
_FRONT = [0.70, 0.0, 0.0]
_SEAT = [-0.10, 0.0, 0.58]
_HEAD = [0.40, 0.0, 0.50]
_SIT = [0.5 * (_SEAT[0] + _HEAD[0]), 0.0, 0.5 * (_SEAT[2] + _HEAD[2])]


def _tube(a: list[float], b: list[float]) -> dict[str, Any]:
    ax, ay, az = (float(v) for v in a)
    bx, by, bz = (float(v) for v in b)
    mid = [0.5 * (ax + bx), 0.5 * (ay + by), 0.5 * (az + bz)]
    d = [bx - ax, by - ay, bz - az]
    length = float(np.linalg.norm(d))
    return {
        "shape": "tube",
        "offset": mid,
        "a": [ax, ay, az],
        "b": [bx, by, bz],
        "size": [length, FRAME_THICKNESS, FRAME_SECTION],  # local after yaw about Y
        "thickness": FRAME_THICKNESS,
        "section": FRAME_SECTION,
        "color": list(SOLID_DIFFUSE_REFLECTANCE),
        "reflective": True,
    }


BIKE_PARTS: list[dict[str, Any]] = [
    {
        "id": "wheel_rear",
        "shape": "wheel_disc",
        "offset": list(_REAR),
        "radius": WHEEL_OUTER_RADIUS,
        "width": WHEEL_TIRE_WIDTH,
        "color": list(SOLID_DIFFUSE_REFLECTANCE),
        "reflective": True,
    },
    {
        "id": "wheel_front",
        "shape": "wheel_disc",
        "offset": list(_FRONT),
        "radius": WHEEL_OUTER_RADIUS,
        "width": WHEEL_TIRE_WIDTH,
        "color": list(SOLID_DIFFUSE_REFLECTANCE),
        "reflective": True,
    },
    {"id": "top_tube", **_tube(_SEAT, _HEAD)},
    {"id": "seat_tube", **_tube(_REAR, _SEAT)},
    {"id": "front_stay", **_tube(_FRONT, _SEAT)},
    {
        "id": "rider_torso",
        "offset": [_SIT[0], _SIT[1], _SIT[2] + 0.18],
        "size": [0.28, 0.20, 0.42],
        "color": list(SOLID_DIFFUSE_REFLECTANCE),
        "reflective": True,
    },
    {
        "id": "rider_head",
        "shape": "sphere",
        "offset": [_SIT[0] + 0.08, _SIT[1], _SIT[2] + 0.49],
        "radius": 0.10,
        "color": list(SOLID_DIFFUSE_REFLECTANCE),
        "reflective": True,
    },
    {
        "id": "arm_right",
        "offset": [_SIT[0] + 0.16, 0.12, _SIT[2] + 0.23],
        "size": [0.24, 0.06, 0.06],
        "color": list(SOLID_DIFFUSE_REFLECTANCE),
        "reflective": True,
    },
    {
        "id": "arm_left",
        "offset": [_SIT[0] + 0.16, -0.12, _SIT[2] + 0.23],
        "size": [0.24, 0.06, 0.06],
        "color": list(SOLID_DIFFUSE_REFLECTANCE),
        "reflective": True,
    },
]

RELAY_WALL_LOCAL_FACE = "-Y"

# AABB of current multi-part bike (hub-frame; for legacy single-box consumers).
BIKE_BOUNDS_SIZE = [1.70, 0.50, 1.50]

REFLECTIVE_SAMPLE_WEIGHT = 6.0
REFLECTIVE_WHEEL_WEIGHT = 5.0


def quat_rotate_vector(q: list[float], v: list[float]) -> np.ndarray:
    qw, qx, qy, qz = map(float, q)
    vx, vy, vz = map(float, v)
    uvx = qy * vz - qz * vy
    uvy = qz * vx - qx * vz
    uvz = qx * vy - qy * vx
    uuvx = qy * uvz - qz * uvy
    uuvy = qz * uvx - qx * uvz
    uuvz = qx * uvy - qy * uvx
    return np.array(
        [
            vx + 2.0 * (qw * uvx + uuvx),
            vy + 2.0 * (qw * uvy + uuvy),
            vz + 2.0 * (qw * uvz + uuvz),
        ],
        dtype=np.float32,
    )


def get_bike_parts(static: dict | None = None) -> list[dict[str, Any]]:
    if static and static.get("dynamic_proxies", {}).get("bike_model", {}).get("parts"):
        return static["dynamic_proxies"]["bike_model"]["parts"]
    return BIKE_PARTS


def get_reference_part(static: dict | None = None) -> dict[str, Any]:
    """Aim / OPL reference: rider torso, else front wheel."""
    parts = get_bike_parts(static)
    for preferred in ("rider_torso", "wheel_front", "wheel_rear", "top_tube"):
        for part in parts:
            if part.get("id") == preferred:
                return part
    if not parts:
        raise ValueError("bike_model has no parts")
    return parts[0]


def is_tube_part(part: dict) -> bool:
    return part.get("shape") == "tube" or ("a" in part and "b" in part)


def is_wheel_part(part: dict) -> bool:
    if part.get("shape") == "wheel_disc":
        return True
    if is_tube_part(part):
        return False
    return str(part.get("id", "")).startswith("wheel_")


def is_sphere_part(part: dict) -> bool:
    if part.get("shape") == "sphere":
        return True
    if is_tube_part(part):
        return False
    return part.get("id") in {"rider_head", "helmet"}


def wheel_radius(part: dict) -> float:
    return float(part.get("radius", WHEEL_OUTER_RADIUS))


def sphere_radius(part: dict) -> float:
    if "radius" in part:
        return float(part["radius"])
    if "size" in part:
        return 0.5 * max(float(s) for s in part["size"][:3])
    return 0.09


def part_hub_world(part: dict, bike_pos: list[float], bike_rot: list[float] | None) -> np.ndarray:
    return np.array(bike_pos, dtype=np.float32) + quat_rotate_vector(bike_rot or [1, 0, 0, 0], part["offset"])


def wheel_rim_point(
    hub: np.ndarray,
    bike_rot: list[float] | None,
    radius: float,
    angle: float,
) -> np.ndarray:
    """Point on tire outer circle; disc in local XZ (axis local Y), parallel to relay wall."""
    q = bike_rot or [1.0, 0.0, 0.0, 0.0]
    local = [radius * float(np.cos(angle)), 0.0, radius * float(np.sin(angle))]
    return hub + quat_rotate_vector(q, local)


def part_world_corners(part: dict, bike_pos: list[float], bike_rot: list[float] | None) -> np.ndarray:
    if is_wheel_part(part):
        hub = part_hub_world(part, bike_pos, bike_rot)
        r = wheel_radius(part)
        pts = [wheel_rim_point(hub, bike_rot, r, t) for t in np.linspace(0, 2 * np.pi, 16, endpoint=False)]
        return np.stack(pts, axis=0)
    if is_tube_part(part):
        # Corners of the oriented tube bounding set (endpoints ± half thickness/section).
        q = bike_rot or [1.0, 0.0, 0.0, 0.0]
        th = 0.5 * float(part.get("thickness", FRAME_THICKNESS))
        sec = 0.5 * float(part.get("section", FRAME_SECTION))
        a = np.asarray(part["a"], dtype=np.float64)
        b = np.asarray(part["b"], dtype=np.float64)
        d = b - a
        length = float(np.linalg.norm(d))
        if length < 1e-9:
            return part_hub_world(part, bike_pos, bike_rot)[None, :]
        # Local frame after yaw: X along tube in XZ, Y = thickness, Z = section.
        # Sample 8 corners at each end in the perpendicular YZ plane of the bike frame approx.
        pts = []
        for p in (a, b):
            for ly in (-th, th):
                for lz in (-sec, sec):
                    local = [float(p[0]), ly, float(p[2]) + lz]
                    # Keep Y offset as thickness; Z offset as section (approx AABB of tube).
                    pts.append(np.array(bike_pos, dtype=np.float32) + quat_rotate_vector(q, local))
        return np.stack(pts, axis=0)
    if is_sphere_part(part):
        center = part_hub_world(part, bike_pos, bike_rot)
        r = sphere_radius(part)
        q = bike_rot or [1.0, 0.0, 0.0, 0.0]
        pts = []
        for angle in np.linspace(0, 2 * np.pi, 16, endpoint=False):
            local = [0.0, r * float(np.cos(angle)), r * float(np.sin(angle))]
            pts.append(center + quat_rotate_vector(q, local))
        return np.stack(pts, axis=0)
    center = part_hub_world(part, bike_pos, bike_rot)
    q = bike_rot or [1.0, 0.0, 0.0, 0.0]
    hx, hy, hz = [0.5 * s for s in part["size"]]
    corners = []
    for lx in (-hx, hx):
        for ly in (-hy, hy):
            for lz in (-hz, hz):
                corners.append(center + quat_rotate_vector(q, [lx, ly, lz]))
    return np.stack(corners, axis=0)


def bike_footprint_yz(part: dict, bike_pos: list[float], bike_rot: list[float] | None) -> tuple[float, float, float, float]:
    c = part_world_corners(part, bike_pos, bike_rot)
    return float(c[:, 1].min()), float(c[:, 1].max()), float(c[:, 2].min()), float(c[:, 2].max())


def world_part_center(bike_pos: list[float], bike_rot: list[float] | None, offset: list[float]) -> list[float]:
    c = np.array(bike_pos, dtype=np.float32) + quat_rotate_vector(bike_rot or [1, 0, 0, 0], offset)
    return c.tolist()


def combined_footprint_yz(parts: list[dict], bike_pos: list[float], bike_rot: list[float] | None) -> tuple[float, float, float, float]:
    y0 = z0 = float("inf")
    y1 = z1 = float("-inf")
    for part in parts:
        py0, py1, pz0, pz1 = bike_footprint_yz(part, bike_pos, bike_rot)
        y0, y1 = min(y0, py0), max(y1, py1)
        z0, z1 = min(z0, pz0), max(z1, pz1)
    return y0, y1, z0, z1


def compute_relay_patch_bounds_yz(
    static: dict | None,
    bike_pos: list[float],
    bike_rot: list[float] | None,
    *,
    patch_half_y: float = 1.2,
    padding_y: float = 0.12,
    padding_z: float = 0.12,
    wall_y_bounds: tuple[float, float] | None = None,
    wall_z_bounds: tuple[float, float] | None = None,
    wall_inset: float = 0.05,
) -> tuple[float, float, float, float]:
    """YZ window on the south relay wall that fully contains bike + rider (incl. both wheels)."""
    fy0, fy1, fz0, fz1 = combined_footprint_yz(get_bike_parts(static), bike_pos, bike_rot)
    y0, y1 = fy0 - padding_y, fy1 + padding_y
    z0, z1 = fz0 - padding_z, fz1 + padding_z

    cy = 0.5 * (fy0 + fy1)
    if 0.5 * (y1 - y0) < patch_half_y:
        y0, y1 = cy - patch_half_y, cy + patch_half_y

    inset = max(0.0, float(wall_inset))
    if wall_y_bounds is not None:
        y_min, y_max = wall_y_bounds
        y0 = max(y_min + inset, y0)
        y1 = min(y_max - inset, y1)
    if wall_z_bounds is not None:
        z_min, z_max = wall_z_bounds
        z0 = max(z_min + inset, z0)
        z1 = min(z_max - inset, z1)
    return y0, y1, z0, z1


def sample_wheel_disc_surface(
    part: dict,
    bike_pos: list[float],
    bike_rot: list[float] | None,
    n: int = 12,
) -> list[tuple[np.ndarray, float]]:
    hub = part_hub_world(part, bike_pos, bike_rot)
    r = wheel_radius(part)
    weight = REFLECTIVE_WHEEL_WEIGHT if part.get("reflective") else 0.80
    n_pts = max(16, n * 3)
    return [(wheel_rim_point(hub, bike_rot, r, 2 * np.pi * k / n_pts), weight) for k in range(n_pts)]


def sample_part_surface(
    part: dict,
    bike_pos: list[float],
    bike_rot: list[float] | None,
    n: int = 6,
    *,
    local_face: str = RELAY_WALL_LOCAL_FACE,
) -> list[tuple[np.ndarray, float]]:
    """Sample points on the bike face visible from the south relay wall (+X world → local -Y)."""
    if is_wheel_part(part):
        return sample_wheel_disc_surface(part, bike_pos, bike_rot, n=n)
    if is_sphere_part(part):
        center = part_hub_world(part, bike_pos, bike_rot)
        r = sphere_radius(part)
        q = bike_rot or [1.0, 0.0, 0.0, 0.0]
        weight = 0.55
        n_pts = max(12, n * 2)
        pts: list[tuple[np.ndarray, float]] = []
        for angle in np.linspace(0, 2 * np.pi, n_pts, endpoint=False):
            local = [0.0, r * float(np.cos(angle)), r * float(np.sin(angle))]
            pts.append((center + quat_rotate_vector(q, local), weight))
        return pts
    center = part_hub_world(part, bike_pos, bike_rot)
    q = bike_rot or [1.0, 0.0, 0.0, 0.0]
    hx, hy, hz = [0.5 * s for s in part["size"]]
    pts: list[tuple[np.ndarray, float]] = []
    weight = REFLECTIVE_SAMPLE_WEIGHT if part.get("reflective") else 0.55

    if local_face == "-Y":
        for u in np.linspace(-hx, hx, n):
            for v in np.linspace(-hz, hz, n):
                pts.append((center + quat_rotate_vector(q, [u, -hy, v]), weight))
    elif local_face == "+Y":
        for u in np.linspace(-hx, hx, n):
            for v in np.linspace(-hz, hz, n):
                pts.append((center + quat_rotate_vector(q, [u, hy, v]), weight))
    elif local_face == "+X":
        for u in np.linspace(-hy, hy, n):
            for v in np.linspace(-hz, hz, n):
                pts.append((center + quat_rotate_vector(q, [hx, u, v]), weight))
    else:
        for u in np.linspace(-hy, hy, n):
            for v in np.linspace(-hz, hz, n):
                pts.append((center + quat_rotate_vector(q, [-hx, u, v]), weight))

    if part.get("reflective"):
        for u in np.linspace(-hx * 0.85, hx * 0.85, max(4, n // 2)):
            for v in np.linspace(-hz * 0.85, hz * 0.85, max(4, n // 2)):
                pts.append((center + quat_rotate_vector(q, [u, -hy, v]), weight * 2.5))
    return pts


def combined_depth_extent_x(parts: list[dict], bike_pos: list[float], bike_rot: list[float] | None) -> tuple[float, float]:
    """World X extent of all parts (depth from south relay wall, normal -X)."""
    xs = np.concatenate([part_world_corners(p, bike_pos, bike_rot)[:, 0] for p in parts])
    return float(xs.min()), float(xs.max())


def combined_depth_extent_y(parts: list[dict], bike_pos: list[float], bike_rot: list[float] | None) -> tuple[float, float]:
    """World Y extent of all parts (road / along-wall axis for Y-depth FBP)."""
    ys = np.concatenate([part_world_corners(p, bike_pos, bike_rot)[:, 1] for p in parts])
    return float(ys.min()), float(ys.max())


def sample_bike_surfaces(
    static: dict | None,
    bike_pos: list[float],
    bike_rot: list[float] | None,
    n: int = 6,
) -> list[tuple[np.ndarray, float]]:
    pts: list[tuple[np.ndarray, float]] = []
    for part in get_bike_parts(static):
        pts.extend(sample_part_surface(part, bike_pos, bike_rot, n=n))
    return pts


def compute_footprint_dm_axis_bounds(
    static: dict | None,
    bike_pos: list[float],
    bike_rot: list[float] | None,
    *,
    span_dm: float = 20.0,
    z_base_dm: float = 0.0,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """2 m x 2 m window in decimeters, centered on bike footprint along wall Y."""
    fy0, fy1, _, _ = combined_footprint_yz(get_bike_parts(static), bike_pos, bike_rot)
    half_m = 0.5 * span_dm / 10.0
    cy_m = 0.5 * (fy0 + fy1)
    y0_dm = (cy_m - half_m) * 10.0
    y1_dm = (cy_m + half_m) * 10.0
    z0_dm = z_base_dm
    z1_dm = z_base_dm + span_dm
    return (y0_dm, y1_dm), (z0_dm, z1_dm)


def save_bike_footprint_preview(
    static: dict | None,
    bike_pos: list[float],
    bike_rot: list[float] | None,
    face_x: float,
    out_path,
    *,
    grid_size: int = 64,
    patch_half_y: float = 1.2,
    padding_y: float = 0.12,
    padding_z: float = 0.12,
    wall_y_bounds: tuple[float, float] | None = None,
    wall_z_bounds: tuple[float, float] | None = None,
    wall_inset: float = 0.0,
    bike_z_ref: float | None = None,
    view_mode: str = "wall",
    axis_y_range: tuple[float, float] | None = None,
    axis_z_range: tuple[float, float] | None = None,
    chrono_map_y_bounds: tuple[float, float] | None = None,
    chrono_map_z_bounds: tuple[float, float] | None = None,
    axis_unit: str | None = None,
    axis_span_dm: float = 20.0,
    axis_major_divisions: int = 8,
) -> None:
    """Draw multi-part bike projection on relay wall (ground-truth geometry check).

    view_mode:
      - "wall": fixed relay-wall Y/Z viewport; bike moves across frames.
      - "patch": bike-centered confocal patch (matches FBP sensor grid per frame).

    axis_unit:
      - "dm": plot directly in decimeters; 8 major cells spanning axis_span_dm (default 20 dm = 2 m).
      - None: legacy grid or axis_y_range mapping.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Rectangle

    _ = bike_z_ref  # legacy arg
    _ = face_x
    patch_y0, patch_y1, patch_z0, patch_z1 = compute_relay_patch_bounds_yz(
        static,
        bike_pos,
        bike_rot,
        patch_half_y=patch_half_y,
        padding_y=padding_y,
        padding_z=padding_z,
        wall_y_bounds=wall_y_bounds,
        wall_z_bounds=wall_z_bounds,
        wall_inset=wall_inset,
    )

    inset = max(0.0, float(wall_inset))
    if view_mode == "patch":
        view_y0, view_y1 = patch_y0, patch_y1
        view_z0, view_z1 = patch_z0, patch_z1
        title = "Bike footprint (confocal patch view)"
    elif view_mode == "wall":
        if wall_y_bounds is None or wall_z_bounds is None:
            raise ValueError("wall_y_bounds and wall_z_bounds required for view_mode='wall'")
        y_min, y_max = wall_y_bounds
        z_min, z_max = wall_z_bounds
        view_y0, view_y1 = y_min + inset, y_max - inset
        view_z0, view_z1 = z_min + inset, z_max - inset
        title = "Bike footprint on relay wall (fixed wall coords)"
    else:
        raise ValueError(f"unknown view_mode: {view_mode!r}")

    use_dm_axes = axis_unit == "dm"
    use_axis_coords = axis_y_range is not None and axis_z_range is not None
    ay0 = ay1 = az0 = az1 = 0.0

    if use_dm_axes:
        (ay0, ay1), (az0, az1) = compute_footprint_dm_axis_bounds(
            static, bike_pos, bike_rot, span_dm=axis_span_dm
        )

        def to_plot(y: float, z: float) -> tuple[float, float]:
            return y * 10.0, z * 10.0

        coord = to_plot
        min_span = 0.12
        use_axis_coords = True
    elif use_axis_coords:
        ay0, ay1 = axis_y_range
        az0, az1 = axis_z_range
        cy0, cy1 = chrono_map_y_bounds if chrono_map_y_bounds is not None else (view_y0, view_y1)
        cz0, cz1 = chrono_map_z_bounds if chrono_map_z_bounds is not None else (view_z0, view_z1)

        def to_plot(y: float, z: float) -> tuple[float, float]:
            px = (y - cy0) / max(cy1 - cy0, 1e-6) * (ay1 - ay0) + ay0
            pz = (z - cz0) / max(cz1 - cz0, 1e-6) * (az1 - az0) + az0
            return px, pz

        coord = to_plot
        min_span = 0.02 * min(ay1 - ay0, az1 - az0)
    else:

        def to_grid(y: float, z: float) -> tuple[float, float]:
            gx = (y - view_y0) / max(view_y1 - view_y0, 1e-6) * (grid_size - 1)
            gz = (z - view_z0) / max(view_z1 - view_z0, 1e-6) * (grid_size - 1)
            return gx, gz

        coord = to_grid
        min_span = 0.5

    fig, ax = plt.subplots(figsize=(8, 8))
    if use_axis_coords:
        ax.set_xlim(ay0, ay1)
        ax.set_ylim(az0, az1)
        if use_dm_axes:
            major_step = axis_span_dm / max(axis_major_divisions, 1)
            ax.set_xticks(np.arange(ay0, ay1 + 0.01, major_step))
            ax.set_yticks(np.arange(az0, az1 + 0.01, major_step))
            ax.grid(True, which="major", color="#444444", linestyle="-", linewidth=0.6, alpha=0.45)
            ax.set_xlabel("wall X (Chrono Y, dm)")
            ax.set_ylabel("wall Z (Chrono Z, dm)")
        else:
            ax.set_xlabel("wall X (Chrono Y)")
            ax.set_ylabel("wall Z (Chrono Z)")
    else:
        ax.set_xlim(0, grid_size)
        ax.set_ylim(0, grid_size)
        ax.set_xlabel("wall X (Chrono Y)")
        ax.set_ylabel("wall Z (Chrono Z)")
    if use_dm_axes:
        title = "Bike footprint on relay wall (dm)"
    ax.set_title(title)

    for part in get_bike_parts(static):
        if is_wheel_part(part):
            hub = part_hub_world(part, bike_pos, bike_rot)
            r = wheel_radius(part)
            gcx, gcz = coord(float(hub[1]), float(hub[2]))
            edge = wheel_rim_point(hub, bike_rot, r, 0.0)
            gex, gez = coord(float(edge[1]), float(edge[2]))
            gr = float(np.hypot(gex - gcx, gez - gcz))
            wheel_color = "#e8e856" if part.get("reflective") else ("#222222" if part["id"].startswith("wheel_") else "#888888")
            label_color = "#333333" if part.get("reflective") else "white"
            ax.add_patch(
                Circle(
                    (gcx, gcz),
                    max(gr, min_span),
                    linewidth=1.2,
                    edgecolor="white",
                    facecolor=wheel_color,
                    alpha=0.85,
                )
            )
            if part["id"] == "wheel_rear":
                ax.text(gcx, gcz, "rear", ha="center", va="center", color=label_color, fontsize=7)
            elif part["id"] == "wheel_front":
                ax.text(gcx, gcz, "front", ha="center", va="center", color=label_color, fontsize=7)
            continue

        if is_sphere_part(part):
            center = part_hub_world(part, bike_pos, bike_rot)
            r = sphere_radius(part)
            gcx, gcz = coord(float(center[1]), float(center[2]))
            edge = center + quat_rotate_vector(bike_rot or [1, 0, 0, 0], [0.0, r, 0.0])
            gex, gez = coord(float(edge[1]), float(edge[2]))
            gr = float(np.hypot(gex - gcx, gez - gcz))
            color = "#c9a88a" if part["id"] == "rider_head" else "#555555"
            ax.add_patch(
                Circle(
                    (gcx, gcz),
                    max(gr, min_span),
                    linewidth=0.8,
                    edgecolor="white",
                    facecolor=color,
                    alpha=0.85,
                )
            )
            continue

        py0, py1, pz0, pz1 = bike_footprint_yz(part, bike_pos, bike_rot)
        gx0, gz0 = coord(py0, pz0)
        gx1, gz1 = coord(py1, pz1)
        if part.get("reflective"):
            color = "#e8e856"
        elif part["id"] in {"rider_head", "helmet"}:
            color = "#c9a88a" if part["id"] == "rider_head" else "#555555"
        elif part["id"].startswith("thigh"):
            color = "#2a2a30"
        elif part["id"] in {"crankset", "saddle"}:
            color = "#888888"
        else:
            color = "#3d7ad4"
        rect = Rectangle(
            (gx0, gz0),
            max(gx1 - gx0, min_span),
            max(gz1 - gz0, min_span),
            linewidth=0.8,
            edgecolor="white",
            facecolor=color,
            alpha=0.85 if part.get("reflective") else 0.65,
        )
        ax.add_patch(rect)

    patch_gx0, patch_gz0 = coord(patch_y0, patch_z0)
    patch_gx1, patch_gz1 = coord(patch_y1, patch_z1)
    ax.add_patch(
        Rectangle(
            (patch_gx0, patch_gz0),
            max(patch_gx1 - patch_gx0, min_span),
            max(patch_gz1 - patch_gz0, min_span),
            linewidth=1.0,
            edgecolor="#88ff88",
            facecolor="none",
            linestyle="--",
            label="confocal scan patch",
        )
    )
    if view_mode == "wall":
        x_annot = ay0 + 0.04 * (ay1 - ay0) if use_axis_coords else 0.02 * grid_size
        z_annot = az1 - 0.04 * (az1 - az0) if use_axis_coords else 0.98 * grid_size
        if use_dm_axes:
            annot = f"bike Y={bike_pos[1] * 10:.1f} dm"
        else:
            annot = f"bike Y={bike_pos[1]:.2f} m"
        ax.text(
            x_annot,
            z_annot,
            annot,
            ha="left",
            va="top",
            color="#cccccc",
            fontsize=8,
        )
    ax.legend(loc="upper right", fontsize=8)
    ax.set_aspect("equal")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
