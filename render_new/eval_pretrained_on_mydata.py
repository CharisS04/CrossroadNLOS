#!/usr/bin/env python3
"""Zero-shot eval: DENALI reg_1dcnn.pth on my-data (no fine-tune)."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from finetune_my_data_denali0917 import (  # noqa: E402
    DEFAULT_CKPT,
    DEFAULT_DATA,
    DEFAULT_POS,
    build_model,
    evaluate,
    load_my_data,
    load_positions,
    location_split,
)
from main_table.data import RegressionArrayDataset, collate_with_meta  # noqa: E402
from main_table.training import set_random_seed  # noqa: E402

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init-ckpt", type=Path, default=DEFAULT_CKPT)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--positions", type=Path, default=DEFAULT_POS)
    parser.add_argument("--out", type=Path, default=ROOT.parent / "outputs/zero_shot/metrics.json")
    args = parser.parse_args()
    set_random_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = args.init_ckpt
    if not ckpt.is_file():
        raise FileNotFoundError(ckpt)

    positions = load_positions(args.positions)
    loc_splits = location_split(100, seed=42)
    print(f"[ckpt] {ckpt}", flush=True)
    t0 = time.time()
    X_list, y_pairs, meta, indices = load_my_data(args.data_dir, positions, loc_splits)
    print(
        f"[data] {len(X_list)} samples  "
        f"train={len(indices['train'])} val={len(indices['val'])} test={len(indices['test'])}  "
        f"load={time.time()-t0:.1f}s",
        flush=True,
    )

    dataset = RegressionArrayDataset(
        X_list, y_pairs, meta, log_transform=False, normalize=False
    )
    loaders = {
        k: DataLoader(
            Subset(dataset, indices[k]),
            batch_size=64,
            shuffle=False,
            num_workers=0,
            collate_fn=collate_with_meta,
        )
        for k in ("train", "val", "test")
    }

    model = build_model(ckpt, device)
    print("[eval] running…", flush=True)
    metrics = {split: evaluate(model, loaders[split], device) for split in ("train", "val", "test")}
    report = {
        "mode": "zero_shot_pretrained_only",
        "checkpoint": str(ckpt),
        "data_dir": str(args.data_dir),
        "split": "location-grouped 70/15/15 seed=42 (same as denali0917)",
        "n_samples": {k: len(indices[k]) for k in indices},
        "metrics": metrics,
        "elapsed_sec": time.time() - t0,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for split, m in metrics.items():
        print(
            f"  {split:5s}  MAE={m['mae']:.4f}m  RMSE={m['rmse']:.4f}m  "
            f"x_mae={m['x_mae']:.4f}  y_mae={m['y_mae']:.4f}",
            flush=True,
        )
    print(f"[done] → {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
