"""Shared helpers for NLOS confocal rendering in render_new."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

CROSSROADS = Path(__file__).resolve().parents[1] / "chrono-main" / "src" / "demos" / "vehicle" / "crossroads"
if CROSSROADS.is_dir() and str(CROSSROADS) not in sys.path:
    sys.path.insert(0, str(CROSSROADS))

import mitsuba as mi

import render_nlos_crossroads as rn


def build_scene_dict_fixed(static: dict, frame: dict, mitsuba_cfg: dict, nlos_cfg: dict) -> dict:
    """Build NLOS scene and fix relay-wall transform (scale = [sz/2, sy/2, 1])."""
    scene = rn.build_nlos_scene_dict(static, frame, mitsuba_cfg, nlos_cfg)
    if not nlos_cfg.get("relay_wall_id"):
        return scene
    resolved = rn.resolve_relay_wall(nlos_cfg, static.get("static_boxes", []))
    relay_center = resolved["center"]
    sy, sz = resolved["size"]
    relay_tr = mi.ScalarTransform4f.translate(mi.ScalarVector3f(*map(float, relay_center)))
    relay_tr = relay_tr @ mi.ScalarTransform4f.rotate(mi.ScalarVector3f(0, 1, 0), -90.0)
    relay_tr = relay_tr @ mi.ScalarTransform4f.scale(mi.ScalarVector3f(sz * 0.5, sy * 0.5, 1.0))
    scene["relay_wall"]["to_world"] = relay_tr
    return scene


def focus_confocal_zup(relay_wall, laser, target_xyz, sensor_origin) -> float:
    """Aim laser at relay-wall point; set confocal sensor laser_bounce_opl (Z-up)."""
    target = mi.ScalarPoint3f(*map(float, target_xyz))
    origin = laser.world_transform().translation()
    ep = mi.traverse(laser)
    ep["to_world"] = mi.Transform4f().look_at(origin=origin, target=target, up=mi.Vector3f(0, 0, 1))
    ep.update()
    lbo = float(math.sqrt(sum((float(a) - float(b)) ** 2 for a, b in zip(target_xyz, sensor_origin))))
    sp = mi.traverse(relay_wall.sensor())
    if "laser_bounce_opl" in sp:
        sp["laser_bounce_opl"] = lbo
    if "laser_target" in sp:
        sp["laser_target"] = target
    sp.update()
    return lbo


def apply_paper_nlos_render_preset(nlos_cfg: dict) -> dict:
    """
    Paper-style transient histogram: full round-trip OPL (incl. SPAD↔wall legs).

    Render with filter_bounces=-1 so the 1-bounce wall peak is recorded; crop it in
    reconstruction via meta ``first_bounce_bin`` (filter_bounces=2 drops the 1b peak).
    """
    cfg = dict(nlos_cfg)
    cfg.update(
        {
            "account_first_and_last_bounces": True,
            "filter_bounces": -1,
            "confocal_render_opl_mode": "full_nlos_bike",
            "auto_start_opl": True,
            "auto_start_opl_mode": "full_nlos_bike",
        }
    )
    return cfg


def transient_curve(img) -> np.ndarray:
    """Extract 1D temporal intensity curve from mitransient render output."""
    tr = np.asarray(img, dtype=np.float32)
    if tr.ndim == 4:
        tr = tr.sum(axis=-1)
    if tr.ndim == 3:
        return tr[0, 0, :]
    if tr.ndim == 2:
        return tr[0, :]
    return tr.reshape(-1)
