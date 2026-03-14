"""
ELIAS — Eyelid Lesion Intelligent Analysis System
src/roi_ablation.py

ROI ablation experiment pipeline.

Runs three conditions with identical cross-validation splits:
  1. full     — original image (baseline)
  2. roi      — clinically defined lower eyelid ROI blurred
  3. non_roi  — area-matched non-ROI region blurred

Condition 2 vs 3 performance gap quantifies spatial specificity
of epiblepharon diagnostic features.

Usage:
    python src/roi_ablation.py \
        --data_dir data/epiblepharon \
        --output_dir outputs/ablation/
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader

from dataset import EyelidDataset
from evaluate import compute_metrics
from model import build_model
from train import train_one_epoch, validate, set_seed


ABLATION_CONDITIONS = ["full", "roi", "non_roi"]


def run_ablation_fold(
    condition: str,
    fold_idx: int,
    train_idx, val_idx,
    args,
    device: str,
):
    train_ds = EyelidDataset(
        args.data_dir, indices=train_idx,
        split="train", ablation_mode=condition,
    )
    val_ds = EyelidDataset(
        args.data_dir, indices=val_idx,
        split="val", ablation_mode=condition,
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True, num_workers=2)
    val_loader   = DataLoader(val_ds, batch_size=args.batch_size,
                              shuffle=False, num_workers=2)

    model     = build_model(device=device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr, weight_decay=1e-4,
    )

    best_auc, best_metrics = 0.0, {}
    for epoch in range(1, args.epochs + 1):
        train_one_epoch(model, train_loader, criterion, optimizer, device)
        _, metrics, _, _ = validate(model, val_loader, criterion, device)
        if metrics["auc"] > best_auc:
            best_auc = metrics["auc"]
            best_metrics = metrics

    return best_metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir",   required=True)
    parser.add_argument("--output_dir", default="outputs/ablation/")
    parser.add_argument("--n_folds",    type=int, default=5)
    parser.add_argument("--epochs",     type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr",         type=float, default=1e-3)
    parser.add_argument("--seed",       type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Shared cross-validation splits (identical across conditions)
    full_ds = EyelidDataset(args.data_dir, split="val", ablation_mode="full")
    labels  = [s[1] for s in full_ds.samples]
    skf     = StratifiedKFold(n_splits=args.n_folds, shuffle=True,
                               random_state=args.seed)
    splits  = list(skf.split(range(len(labels)), labels))

    results = {c: [] for c in ABLATION_CONDITIONS}

    for condition in ABLATION_CONDITIONS:
        print(f"\n{'='*60}")
        print(f"  ABLATION CONDITION: {condition.upper()}")
        print(f"{'='*60}")
        for fold_idx, (train_idx, val_idx) in enumerate(splits):
            metrics = run_ablation_fold(
                condition, fold_idx,
                train_idx.tolist(), val_idx.tolist(),
                args, device,
            )
            results[condition].append(metrics)
            print(f"  Fold {fold_idx+1} | AUC={metrics['auc']:.4f}  "
                  f"F1={metrics['f1']:.4f}")

    # Summary table
    print(f"\n{'='*60}")
    print("  ABLATION RESULTS SUMMARY")
    print(f"{'='*60}")
    print(f"  {'Condition':<12} {'AUC':>10} {'Sensitivity':>12} "
          f"{'Specificity':>12} {'F1':>8}")
    print(f"  {'-'*56}")
    for cond, fold_metrics in results.items():
        auc  = np.mean([m["auc"]         for m in fold_metrics])
        sen  = np.mean([m["sensitivity"] for m in fold_metrics])
        spe  = np.mean([m["specificity"] for m in fold_metrics])
        f1   = np.mean([m["f1"]          for m in fold_metrics])
        print(f"  {cond:<12} {auc:>10.4f} {sen:>12.4f} {spe:>12.4f} {f1:>8.4f}")

    with open(out_dir / "ablation_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[ELIAS] Ablation results saved to {out_dir}")


if __name__ == "__main__":
    main()
