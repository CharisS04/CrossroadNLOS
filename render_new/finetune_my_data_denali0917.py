#!/usr/bin/env python3
"""Fine-tune DENALI MediumConv1DNetReg on my-data → render_new/data/denali0917.

Reads DENALI-layout folders under render_new/data/my-data/data/:
  {obj}_{size}_3x3_{light}_NLOSdata/spad_histogram/{loc:03d}.npy  shape (3,3,3,128)
explodes the 3 repeats into separate (3,3,128) samples. Labels from
render_new/data/my-data/assets/bike_positions.json (frame{k}_tag1 → [x,y,z]).

Split is location-grouped 70/15/15 over the 100 gantry ids (same loc never
crosses train/val/test). Init from reg_1dcnn.pth unless --from-scratch.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parent
DENALI_BENCH = WORKSPACE / "denali-main" / "benchmark"
if str(DENALI_BENCH) not in sys.path:
    sys.path.insert(0, str(DENALI_BENCH))

from main_table.data import RegressionArrayDataset, collate_with_meta  # noqa: E402
from main_table.loaders import materialize_lazy_layers  # noqa: E402
from main_table.metrics import compute_regression_metrics  # noqa: E402
from main_table.models import MediumConv1DNetReg  # noqa: E402
from main_table.training import set_random_seed  # noqa: E402

DEFAULT_DATA = ROOT / "data" / "my-data" / "data"
DEFAULT_POS = ROOT / "data" / "my-data" / "assets" / "bike_positions.json"
DEFAULT_CKPT = (
    WORKSPACE / "denali-main" / "benchmark" / "main_table" / "checkpoints" / "reg_1dcnn.pth"
)
DEFAULT_OUT = WORKSPACE / "outputs" / "finetune"
EXPECTED = (3, 3, 128)
FOLDER_RE = re.compile(
    r"^(?P<obj>.+)_(?P<size>small|large)_3x3_(?P<light>lighton|lightoff)_NLOSdata$"
)


def load_positions(path: Path) -> dict[int, tuple[float, float]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    out: dict[int, tuple[float, float]] = {}
    for k, v in raw.items():
        # frame12_tag1
        m = re.match(r"frame(\d+)_tag1$", str(k))
        if not m:
            continue
        loc = int(m.group(1))
        out[loc] = (float(v[0]), float(v[1]))
    if len(out) != 100:
        raise RuntimeError(f"expected 100 positions, got {len(out)} from {path}")
    return out


def location_split(n_loc: int = 100, seed: int = 42) -> dict[str, set[int]]:
    rng = np.random.default_rng(seed)
    ids = np.arange(n_loc)
    rng.shuffle(ids)
    n_train = int(round(0.70 * n_loc))
    n_val = int(round(0.15 * n_loc))
    train = set(int(i) for i in ids[:n_train])
    val = set(int(i) for i in ids[n_train : n_train + n_val])
    test = set(int(i) for i in ids[n_train + n_val :])
    return {"train": train, "val": val, "test": test}


def load_my_data(
    data_dir: Path,
    positions: dict[int, tuple[float, float]],
    loc_splits: dict[str, set[int]],
    *,
    limit_folders: int = 0,
) -> tuple[list[np.ndarray], list[list[float]], dict[str, list], dict[str, list[int]]]:
    folders = sorted(p for p in data_dir.iterdir() if p.is_dir() and p.name.endswith("_NLOSdata"))
    if limit_folders > 0:
        folders = folders[:limit_folders]
    if not folders:
        raise FileNotFoundError(f"no *_NLOSdata folders under {data_dir}")

    X_list: list[np.ndarray] = []
    y_pairs: list[list[float]] = []
    meta: dict[str, list] = {
        "sample_id": [],
        "folder": [],
        "object": [],
        "size": [],
        "lighting": [],
        "location": [],
        "repeat": [],
        "split": [],
    }
    indices: dict[str, list[int]] = {"train": [], "val": [], "test": []}
    loc_to_split = {}
    for sp, locs in loc_splits.items():
        for loc in locs:
            loc_to_split[loc] = sp

    for folder in folders:
        m = FOLDER_RE.match(folder.name)
        if not m:
            raise ValueError(f"unexpected folder name: {folder.name}")
        obj, size, light = m.group("obj"), m.group("size"), m.group("light")
        hist_dir = folder / "spad_histogram"
        for npy in sorted(hist_dir.glob("*.npy")):
            loc = int(npy.stem)
            if loc not in positions:
                raise KeyError(f"location {loc} missing in bike_positions.json")
            if loc not in loc_to_split:
                continue
            stack = np.load(npy).astype(np.float32)
            if stack.shape != (3, 3, 3, 128):
                raise ValueError(f"{npy}: expected (3,3,3,128), got {stack.shape}")
            xy = positions[loc]
            split = loc_to_split[loc]
            for rep in range(3):
                cube = stack[rep]
                if not np.isfinite(cube).all():
                    raise ValueError(f"non-finite values in {npy} rep={rep}")
                idx = len(X_list)
                X_list.append(cube)
                y_pairs.append([xy[0], xy[1]])
                sid = f"{folder.name}/{npy.name}#r{rep}"
                meta["sample_id"].append(sid)
                meta["folder"].append(folder.name)
                meta["object"].append(obj)
                meta["size"].append(size)
                meta["lighting"].append(light)
                meta["location"].append(loc)
                meta["repeat"].append(rep)
                meta["split"].append(split)
                indices[split].append(idx)

    return X_list, y_pairs, meta, indices


def make_loaders(dataset, indices, batch_size):
    return {
        k: DataLoader(
            Subset(dataset, indices[k]),
            batch_size=batch_size,
            shuffle=(k == "train"),
            collate_fn=collate_with_meta,
            num_workers=0,
        )
        for k in ("train", "val", "test")
    }


def build_model(init_ckpt: Path | None, device: torch.device) -> MediumConv1DNetReg:
    model = MediumConv1DNetReg().to(device)
    materialize_lazy_layers(model, device=device)
    if init_ckpt is None:
        return model
    payload = torch.load(init_ckpt, map_location="cpu", weights_only=False)
    state = (
        payload["model_state_dict"]
        if isinstance(payload, dict) and "model_state_dict" in payload
        else payload
    )
    model.load_state_dict(state, strict=True)
    return model.to(device)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    preds, targets = [], []
    for x, y, _ in loader:
        preds.append(model(x.to(device)).cpu())
        targets.append(y)
    return compute_regression_metrics(torch.cat(preds), torch.cat(targets))


def train_one_epoch(model, loader, optim, crit, device):
    model.train()
    total, n = 0.0, 0
    for x, y, _ in loader:
        x, y = x.to(device), y.to(device)
        optim.zero_grad(set_to_none=True)
        loss = crit(model(x), y)
        loss.backward()
        optim.step()
        total += float(loss.item())
        n += int(y.shape[0])
    return total / max(n, 1)


def write_split_lists(out_dir: Path, meta: dict, indices: dict[str, list[int]]) -> None:
    for split, idxs in indices.items():
        path = out_dir / f"{split}.txt"
        lines = [meta["sample_id"][i] for i in idxs]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--positions", type=Path, default=DEFAULT_POS)
    ap.add_argument("--init-ckpt", type=Path, default=DEFAULT_CKPT)
    ap.add_argument("--from-scratch", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--limit-folders", type=int, default=0, help="debug: only first N folders")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    out_dir = args.out_dir if args.out_dir.is_absolute() else ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    set_random_seed(args.seed)
    device = torch.device(args.device)

    positions = load_positions(args.positions)
    loc_splits = location_split(100, seed=args.seed)
    print(
        f"[split] locations train={len(loc_splits['train'])} "
        f"val={len(loc_splits['val'])} test={len(loc_splits['test'])}",
        flush=True,
    )

    t_load = time.time()
    X_list, y_pairs, meta, indices = load_my_data(
        args.data_dir,
        positions,
        loc_splits,
        limit_folders=args.limit_folders,
    )
    print(
        f"[data] loaded {len(X_list)} samples in {time.time() - t_load:.1f}s  "
        f"train={len(indices['train'])} val={len(indices['val'])} test={len(indices['test'])}",
        flush=True,
    )
    write_split_lists(out_dir, meta, indices)
    (out_dir / "location_splits.json").write_text(
        json.dumps({k: sorted(v) for k, v in loc_splits.items()}, indent=2),
        encoding="utf-8",
    )

    # Match DENALI default preprocessing for reg_1dcnn cell? Official uses
    # log_transform=False, normalize=False in the bundled ckpt config.
    dataset = RegressionArrayDataset(
        X_list,
        y_pairs,
        meta={"sizes": ["n/a"] * len(X_list), "sample_id": meta["sample_id"]},
        log_transform=False,
        normalize=False,
    )
    if args.smoke:
        args.epochs = 1
        args.limit_folders = args.limit_folders or 2

    loaders = make_loaders(dataset, indices, args.batch_size)
    init_ckpt = None if args.from_scratch else args.init_ckpt
    if init_ckpt is not None and not init_ckpt.is_file():
        raise FileNotFoundError(init_ckpt)
    print(f"[model] init={'scratch' if init_ckpt is None else init_ckpt}", flush=True)
    model = build_model(init_ckpt, device)
    optim = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.999), eps=1e-8)
    crit = nn.MSELoss(reduction="sum")

    config = {
        "lr": args.lr,
        "num_epochs": args.epochs,
        "batch_size": args.batch_size,
        "random_state": args.seed,
        "log_transform": False,
        "normalize": False,
        "init_ckpt": None if init_ckpt is None else str(init_ckpt),
        "from_scratch": bool(args.from_scratch),
        "data_dir": str(args.data_dir),
        "positions": str(args.positions),
        "split": "location-grouped 70/15/15",
        "n_samples": {k: len(v) for k, v in indices.items()},
    }

    best_mae = float("inf")
    best_epoch = 0
    best_state = None
    best_val = {}
    history = []
    t0 = time.time()
    print(f"[train] epochs={args.epochs} device={device}", flush=True)
    for epoch in range(1, args.epochs + 1):
        tr_loss = train_one_epoch(model, loaders["train"], optim, crit, device)
        val_m = evaluate(model, loaders["val"], device)
        history.append({"epoch": epoch, "train_sum_mse_over_n": tr_loss, "val": val_m})
        mark = ""
        if val_m["mae"] < best_mae:
            best_mae = val_m["mae"]
            best_epoch = epoch
            best_val = val_m
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            mark = " *best*"
        print(
            f"  epoch {epoch:>3}/{args.epochs}  loss={tr_loss:.4f}  "
            f"val_mae={val_m['mae']:.4f}  val_rmse={val_m['rmse']:.4f}{mark}",
            flush=True,
        )

    assert best_state is not None
    model.load_state_dict(best_state)
    test_m = evaluate(model, loaders["test"], device)
    ckpt_path = out_dir / "best_val_reg_1dcnn_denali0917.pth"
    torch.save(
        {
            "model_state_dict": best_state,
            "epoch": best_epoch,
            "val_metrics": best_val,
            "test_metrics": test_m,
            "config": config,
        },
        ckpt_path,
    )
    metrics = {
        "best_epoch": best_epoch,
        "val": best_val,
        "test": test_m,
        "checkpoint": str(ckpt_path),
        "elapsed_sec": time.time() - t0,
        "config": config,
        "n_samples": config["n_samples"],
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(
        f"[done] best_epoch={best_epoch}  val_mae={best_val['mae']:.4f}  "
        f"test_mae={test_m['mae']:.4f}  → {out_dir}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
