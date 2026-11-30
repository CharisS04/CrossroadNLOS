#!/usr/bin/env python3
"""
Export Mitsuba confocal render output to paper_nature2026 ``iter_*.npy`` format.

Expects native render products (no downsampling):
  - spad_histogram.npy   (zones_y, zones_x, num_bins)
  - zone_wall_points.npy (zones_y, zones_x, 3)
  - meta.json            (sensor_origin, zones, ...)
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
PAPER_ZONES = 10


def export_paper_iter_from_render(
    render_dir: Path,
    out_dir: Path,
    *,
    frame_index: int = 1,
    capture_name: str = "bike_reconstruction",
) -> Path:
    """Build ``iter_{n}.npy`` from a completed ``render_nlos_spad_grid.py`` output folder."""
    render_dir = render_dir.resolve()
    hist_path = render_dir / "spad_histogram.npy"
    wall_path = render_dir / "zone_wall_points.npy"
    meta_path = render_dir / "meta.json"
    for p in (hist_path, wall_path, meta_path):
        if not p.is_file():
            raise FileNotFoundError(f"Missing render artifact: {p}")

    hist = np.load(hist_path).astype(np.float32)
    wall = np.load(wall_path).astype(np.float32)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    zones = meta.get("zones", list(hist.shape[:2]))
    zones_y, zones_x = int(zones[0]), int(zones[1])
    if hist.shape[:2] != (zones_y, zones_x) or wall.shape[:2] != (zones_y, zones_x):
        raise ValueError(
            f"Histogram/wall shape mismatch: hist={hist.shape}, wall={wall.shape}, meta zones={zones}"
        )

    sensor = np.asarray(meta["sensor_origin"], dtype=np.float64)
    wall_flat = wall.reshape(-1, 3)
    point_cloud = wall_flat - sensor.reshape(1, 3)
    histogram = hist.reshape(-1, hist.shape[-1])

    cap_dir = out_dir.resolve() / capture_name
    cap_dir.mkdir(parents=True, exist_ok=True)

    iter_path = cap_dir / f"iter_{frame_index}.npy"
    np.save(iter_path, np.array({"histogram": histogram, "point_cloud": point_cloud}, dtype=object))

    np.save(cap_dir / f"spad_histogram_{frame_index:02d}.npy", hist)
    np.save(cap_dir / f"zone_wall_points_{frame_index:02d}.npy", wall)

    meta_out = {
        "format": "paper_nature2026_iter",
        "capture_name": capture_name,
        "frame_index": frame_index,
        "render_dir": str(render_dir),
        "zones": [zones_y, zones_x],
        "num_pixels": int(zones_y * zones_x),
        "num_bins": int(hist.shape[-1]),
        "histogram_layout": "zones_y_zones_x_bins",
        "sensor_origin": sensor.tolist(),
        "render_meta": {
            "start_opl": meta.get("start_opl"),
            "bin_width_opl": meta.get("bin_width_opl"),
            "spp": meta.get("spp"),
            "scan_window": meta.get("scan_window"),
            "paper_nlos_render": meta.get("paper_nlos_render", False),
        },
        "files": {
            f"iter_{frame_index}.npy": "paper dict: histogram (N, T), point_cloud (N, 3)",
            f"spad_histogram_{frame_index:02d}.npy": f"float32 ({zones_y}, {zones_x}, {hist.shape[-1]})",
            f"zone_wall_points_{frame_index:02d}.npy": f"float32 ({zones_y}, {zones_x}, 3) world coords",
        },
        "note": (
            "Native render grid (no subsampling). "
            "point_cloud = wall_point - sensor_origin for paper_nature2026/reconstruction.py."
        ),
    }
    (cap_dir / f"meta_frame_{frame_index:02d}.json").write_text(
        json.dumps(meta_out, indent=2), encoding="utf-8"
    )
    return iter_path


def render_paper_frame(
    *,
    output: Path,
    frame_index: int = 1,
    spp: int = 2048,
    scan_window: str = "bike_cover",
    paper_opl: bool = False,
    export_dir: Path | None = None,
    capture_name: str = "bike_reconstruction",
    input_root: Path | None = None,
) -> Path:
    """Run 10×10 Mitsuba confocal render and export ``iter_{n}.npy``."""
    input_root = (input_root or ROOT).resolve()
    output = output.resolve()
    export_dir = (export_dir or ROOT / "data_bike").resolve()

    cmd = [
        sys.executable,
        str(ROOT / "render_nlos_spad_grid.py"),
        "--input",
        str(input_root),
        "--output",
        str(output),
        "--paper-grid",
        "--scan-window",
        scan_window,
        "--spp",
        str(spp),
    ]
    if paper_opl:
        cmd.append("--paper-opl")
    cmd.append("--no-simple-box")
    cmd.extend(
        [
            "--export-paper-dir",
            str(export_dir),
            "--paper-frame-index",
            str(frame_index),
            "--paper-capture-name",
            capture_name,
        ]
    )
    print("Render:", " ".join(cmd))
    result = subprocess.run(cmd, cwd=str(ROOT))
    if result.returncode != 0:
        raise RuntimeError(f"Render failed with exit code {result.returncode}")

    iter_path = export_dir / capture_name / f"iter_{frame_index}.npy"
    if not iter_path.is_file():
        raise FileNotFoundError(f"Expected export missing: {iter_path}")
    return iter_path


def main() -> None:
    ap = argparse.ArgumentParser(description="Export native 10×10 render to paper iter_*.npy")
    ap.add_argument(
        "--render-dir",
        type=Path,
        default=None,
        help="Completed render output (spad_histogram.npy + zone_wall_points.npy)",
    )
    ap.add_argument("--out-dir", type=Path, default=Path("data_bike"))
    ap.add_argument("--frame-index", type=int, default=1)
    ap.add_argument("--capture-name", default="bike_reconstruction")
    ap.add_argument("--render", action="store_true", help="Run 10×10 Mitsuba render first")
    ap.add_argument(
        "--render-output",
        type=Path,
        default=Path("data_bike/render_frame_01"),
        help="Render output dir when --render",
    )
    ap.add_argument("--spp", type=int, default=2048)
    ap.add_argument("--scan-window", default="bike_cover")
    ap.add_argument("--paper-opl", action="store_true")
    args = ap.parse_args()

    if args.render:
        iter_path = render_paper_frame(
            output=args.render_output,
            frame_index=args.frame_index,
            spp=args.spp,
            scan_window=args.scan_window,
            paper_opl=args.paper_opl,
            export_dir=args.out_dir,
            capture_name=args.capture_name,
        )
    else:
        if args.render_dir is None:
            raise SystemExit("Provide --render-dir or pass --render")
        iter_path = export_paper_iter_from_render(
            args.render_dir,
            args.out_dir,
            frame_index=args.frame_index,
            capture_name=args.capture_name,
        )

    data = np.load(iter_path, allow_pickle=True).item()
    print(f"Exported paper frame -> {iter_path}")
    print(f"  histogram {data['histogram'].shape}  point_cloud {data['point_cloud'].shape}")
    print(f"  histogram sum={data['histogram'].sum():.4f}  max={data['histogram'].max():.4f}")


if __name__ == "__main__":
    main()
