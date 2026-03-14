"""
ELIAS — Eyelid Lesion Intelligent Analysis System
src/train.py

Five-fold cross-validation training pipeline.

Usage:
    python src/train.py --data_dir data/epiblepharon --output_dir outputs/
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader

from dataset import EyelidDataset
from evaluate import compute_metrics
from model import build_model


def parse_args():
    parser = argparse.ArgumentParser(description="ELIAS 5-Fold Cross-Validation Training")
    parser.add_argument("--data_dir",    type=str, required=True)
    parser.add_argument("--output_dir",  type=str, default="outputs/")
    parser.add_argument("--n_folds",     type=int, default=5)
    parser.add_argument("--epochs",      type=int, default=30)
    parser.add_argument("--batch_size",  type=int, default=16)
    parser.add_argument("--lr",          type=float, default=1e-3)
    parser.add_argument("--weight_decay",type=float, default=1e-4)
    parser.add_argument("--disease",     type=str, default="epiblepharon")
    parser.add_argument("--ablation",    type=str, default="full",
                        choices=["full", "roi", "non_roi"])
    parser.add_argument("--roi_config",  type=str, default=None)
    parser.add_argument("--seed",        type=int, default=42)
    return parser.parse_args()


def set_seed(seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device).unsqueeze(1)
        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * images.size(0)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_probs, all_labels = [], []

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device).unsqueeze(1)
        logits = model(images)
        loss = criterion(logits, labels)
        total_loss += loss.item() * images.size(0)

        probs = torch.sigmoid(logits).squeeze(1).cpu().numpy()
        all_probs.extend(probs.tolist())
        all_labels.extend(labels.squeeze(1).cpu().numpy().tolist())

    metrics = compute_metrics(np.array(all_labels), np.array(all_probs))
    return total_loss / len(loader.dataset), metrics, all_labels, all_probs


def run_fold(
    fold_idx, train_indices, val_indices,
    full_dataset_samples, args, device
):
    print(f"\n{'='*60}")
    print(f"  FOLD {fold_idx + 1}/{args.n_folds}  |  "
          f"train={len(train_indices)}  val={len(val_indices)}")
    print(f"{'='*60}")

    # Datasets
    train_ds = EyelidDataset(
        args.data_dir, indices=train_indices,
        split="train", ablation_mode=args.ablation,
    )
    val_ds = EyelidDataset(
        args.data_dir, indices=val_indices,
        split="val", ablation_mode=args.ablation,
    )

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,  num_workers=2)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False, num_workers=2)

    # Model, loss, optimizer
    model     = build_model(disease=args.disease, device=device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    history = {"train_loss": [], "val_loss": [], "val_auc": []}
    best_auc = 0.0
    best_state = None

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, metrics, _, _ = validate(model, val_loader, criterion, device)
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_auc"].append(metrics["auc"])

        if metrics["auc"] > best_auc:
            best_auc = metrics["auc"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        elapsed = time.time() - t0
        print(
            f"  Epoch {epoch:02d}/{args.epochs}  "
            f"train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  "
            f"AUC={metrics['auc']:.4f}  "
            f"Sen={metrics['sensitivity']:.3f}  Spe={metrics['specificity']:.3f}  "
            f"F1={metrics['f1']:.3f}  [{elapsed:.1f}s]"
        )

    # Load best checkpoint and re-evaluate
    model.load_state_dict(best_state)
    _, best_metrics, all_labels, all_probs = validate(model, val_loader, criterion, device)

    print(f"\n  ✅ Fold {fold_idx+1} Best AUC: {best_metrics['auc']:.4f}")
    return model, best_state, best_metrics, history, all_labels, all_probs


def main():
    args = parse_args()
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[ELIAS] Disease: {args.disease}")
    print(f"[ELIAS] Ablation: {args.ablation}")
    print(f"[ELIAS] Device: {device}")

    # Build full dataset to get labels for stratified split
    full_ds = EyelidDataset(args.data_dir, split="val", ablation_mode="full")
    labels = [s[1] for s in full_ds.samples]
    indices = list(range(len(labels)))

    skf = StratifiedKFold(n_splits=args.n_folds, shuffle=True, random_state=args.seed)
    fold_splits = list(skf.split(indices, labels))

    all_fold_metrics = []
    all_oof_labels, all_oof_probs = [], []

    for fold_idx, (train_idx, val_idx) in enumerate(fold_splits):
        _, best_state, metrics, history, fold_labels, fold_probs = run_fold(
            fold_idx, train_idx.tolist(), val_idx.tolist(),
            full_ds.samples, args, device
        )
        all_fold_metrics.append(metrics)
        all_oof_labels.extend(fold_labels)
        all_oof_probs.extend(fold_probs)

        # Save fold checkpoint
        fold_dir = output_dir / f"fold_{fold_idx + 1:02d}"
        fold_dir.mkdir(exist_ok=True)
        torch.save(best_state, fold_dir / "best_model.pt")
        with open(fold_dir / "metrics.json", "w") as f:
            json.dump({"metrics": metrics, "history": history}, f, indent=2)

    # Summary
    print(f"\n{'='*60}")
    print("  CROSS-VALIDATION SUMMARY")
    print(f"{'='*60}")
    for metric in ["auc", "sensitivity", "specificity", "f1"]:
        vals = [m[metric] for m in all_fold_metrics]
        print(f"  {metric.upper():12s}: {np.mean(vals):.4f} ± {np.std(vals):.4f}")

    overall = compute_metrics(np.array(all_oof_labels), np.array(all_oof_probs))
    print(f"\n  Overall OOF AUC: {overall['auc']:.4f}")

    with open(output_dir / "cv_summary.json", "w") as f:
        json.dump({
            "fold_metrics": all_fold_metrics,
            "overall_oof": overall,
            "args": vars(args),
        }, f, indent=2)

    print(f"\n[ELIAS] Results saved to {output_dir}")


if __name__ == "__main__":
    main()
