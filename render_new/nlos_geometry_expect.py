"""Geometry helpers for confocal expected OPL / peak gating."""

from __future__ import annotations

import math

import numpy as np


def quat_wxyz_to_R(q) -> np.ndarray:
    w, x, y, z = map(float, q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def quat_multiply_wxyz(q1, q2) -> tuple[float, float, float, float]:
    w1, x1, y1, z1 = map(float, q1)
    w2, x2, y2, z2 = map(float, q2)
    return (
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    )


def quat_from_axis_angle_wxyz(axis, angle_rad: float) -> tuple[float, float, float, float]:
    ax = np.asarray(axis, dtype=np.float64)
    n = float(np.linalg.norm(ax))
    if n < 1e-12:
        return (1.0, 0.0, 0.0, 0.0)
    ax = ax / n
    half = 0.5 * float(angle_rad)
    s = math.sin(half)
    return (math.cos(half), float(ax[0] * s), float(ax[1] * s), float(ax[2] * s))


def nearest_point_on_oriented_box(
    wall_pt,
    box_center,
    box_size,
    box_quat_wxyz=(1.0, 0.0, 0.0, 0.0),
) -> np.ndarray:
    """Closest point on an oriented AABB (Chrono quat wxyz) to wall_pt."""
    c = np.asarray(box_center, dtype=np.float64)
    half = 0.5 * np.asarray(box_size, dtype=np.float64)
    R = quat_wxyz_to_R(box_quat_wxyz)
    local = R.T @ (np.asarray(wall_pt, dtype=np.float64) - c)
    clamped = np.clip(local, -half, half)
    return c + R @ clamped


def nearest_point_on_sphere(wall_pt, center, radius: float) -> np.ndarray:
    c = np.asarray(center, dtype=np.float64)
    p = np.asarray(wall_pt, dtype=np.float64)
    d = p - c
    n = float(np.linalg.norm(d))
    r = float(radius)
    if n < 1e-12:
        return c + np.array([r, 0.0, 0.0], dtype=np.float64)
    if n <= r:
        return p
    return c + d * (r / n)


def nearest_point_on_cylinder(wall_pt, p0, p1, radius: float) -> np.ndarray:
    """Nearest point on a finite solid cylinder (side + caps)."""
    a0 = np.asarray(p0, dtype=np.float64)
    a1 = np.asarray(p1, dtype=np.float64)
    p = np.asarray(wall_pt, dtype=np.float64)
    axis = a1 - a0
    length = float(np.linalg.norm(axis))
    r = float(radius)
    if length < 1e-12:
        return nearest_point_on_sphere(p, a0, r)
    a_hat = axis / length
    t = float(np.dot(p - a0, a_hat))
    t_clamped = min(max(t, 0.0), length)
    axis_pt = a0 + t_clamped * a_hat
    radial = p - axis_pt
    # Remove any residual axis component from numeric drift
    radial = radial - np.dot(radial, a_hat) * a_hat
    rn = float(np.linalg.norm(radial))
    on_cap = t_clamped <= 1e-12 or t_clamped >= length - 1e-12
    if rn < 1e-12:
        # Pick a stable perpendicular direction
        tmp = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if abs(float(np.dot(tmp, a_hat))) > 0.9:
            tmp = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        radial = np.cross(a_hat, tmp)
        rn = float(np.linalg.norm(radial))
    if on_cap:
        if rn <= r:
            return axis_pt
        return axis_pt + radial * (r / rn)
    if rn <= r:
        return p
    return axis_pt + radial * (r / rn)


def nearest_point_on_bike_part(wall_pt, part: dict, bike_pos, bike_rot) -> np.ndarray:
    """
    Closest point on one bike/rider part (wheel cylinder, tube box, sphere, or AABB).
    Tubes use bike_rot ∘ Ry(-atan2(dz,dx)), matching make_tube_dict.
    """
    import bike_model as bm

    q = bike_rot or [1.0, 0.0, 0.0, 0.0]
    if bm.is_wheel_part(part):
        hub = np.asarray(bm.world_part_center(bike_pos, q, part["offset"]), dtype=np.float64)
        y_axis = bm.quat_rotate_vector(q, [0.0, 1.0, 0.0]).astype(np.float64)
        half_w = 0.5 * float(part.get("width", bm.WHEEL_TIRE_WIDTH))
        p0 = hub - half_w * y_axis
        p1 = hub + half_w * y_axis
        return nearest_point_on_cylinder(wall_pt, p0, p1, bm.wheel_radius(part))
    if bm.is_sphere_part(part):
        c = bm.world_part_center(bike_pos, q, part["offset"])
        return nearest_point_on_sphere(wall_pt, c, bm.sphere_radius(part))
    if bm.is_tube_part(part):
        a = np.asarray(part["a"], dtype=np.float64)
        b = np.asarray(part["b"], dtype=np.float64)
        mid = 0.5 * (a + b)
        d = b - a
        length = float(np.linalg.norm(d))
        if length < 1e-9:
            length = 1e-3
        thickness = float(part.get("thickness", part.get("size", [0, bm.FRAME_THICKNESS, 0])[1]))
        section = float(part.get("section", part.get("size", [0, 0, bm.FRAME_SECTION])[2]))
        alpha = math.atan2(float(d[2]), float(d[0]))
        q_yaw = quat_from_axis_angle_wxyz([0.0, 1.0, 0.0], -alpha)
        q_total = quat_multiply_wxyz(q, q_yaw)
        center = bm.world_part_center(bike_pos, q, mid.tolist())
        return nearest_point_on_oriented_box(
            wall_pt, center, [length, thickness, section], q_total
        )
    center = bm.world_part_center(bike_pos, q, part["offset"])
    return nearest_point_on_oriented_box(wall_pt, center, part["size"], q)


def expected_bin_aabb(
    wall_pt,
    box_center,
    box_size,
    box_quat_wxyz,
    *,
    start_opl: float,
    bin_width_opl: float,
) -> tuple[int, float, np.ndarray]:
    """
    Confocal hidden OPL ≈ 2 * |wall - nearest_point_on_box|.
    Matches simple-box geometry better than a single vest-center point.
    """
    npt = nearest_point_on_oriented_box(wall_pt, box_center, box_size, box_quat_wxyz)
    opl = 2.0 * float(np.linalg.norm(np.asarray(wall_pt, dtype=np.float64) - npt))
    ebin = int(round((opl - start_opl) / bin_width_opl))
    return ebin, opl, npt


def first_significant_peak(
    hist_1d: np.ndarray,
    *,
    lo: int,
    hi: int,
    rel_threshold: float = 0.35,
) -> int:
    """
    Earliest local peak in [lo, hi) that is >= rel_threshold * max(segment).
    Prefers first-arrival (nearest surface) over later stronger multipath.
    Returns absolute bin index, or -1.
    """
    lo = max(0, int(lo))
    hi = min(len(hist_1d), int(hi))
    if lo >= hi:
        return -1
    seg = np.asarray(hist_1d[lo:hi], dtype=np.float64)
    peak_val = float(seg.max())
    if peak_val <= 0:
        return -1
    thr = rel_threshold * peak_val
    # pad for neighbor compare
    for i in range(seg.size):
        v = float(seg[i])
        if v < thr:
            continue
        left = float(seg[i - 1]) if i > 0 else -1.0
        right = float(seg[i + 1]) if i + 1 < seg.size else -1.0
        if v >= left and v >= right:
            return lo + i
    return lo + int(np.argmax(seg))
