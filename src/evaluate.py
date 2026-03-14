"""
ELIAS — Eyelid Lesion Intelligent Analysis System
src/evaluate.py

Evaluation metrics: AUC, sensitivity, specificity, F1.
"""

from typing import Dict
import numpy as np
from sklearn.metrics import (
    roc_auc_score, confusion_matrix, f1_score, roc_curve
)


def compute_metrics(
    labels: np.ndarray,
    probs: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """
    Compute classification metrics for binary predictions.

    Args:
        labels:    Ground truth binary labels (0 or 1).
        probs:     Predicted probabilities for positive class.
        threshold: Decision threshold for binary predictions.

    Returns:
        Dict with keys: auc, sensitivity, specificity, f1, threshold
    """
    preds = (probs >= threshold).astype(int)

    auc = roc_auc_score(labels, probs)
    tn, fp, fn, tp = confusion_matrix(labels, preds, labels=[0, 1]).ravel()

    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity  = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    f1           = f1_score(labels, preds, zero_division=0)

    return {
        "auc":         float(auc),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "f1":          float(f1),
        "threshold":   threshold,
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
    }


def find_optimal_threshold(labels: np.ndarray, probs: np.ndarray) -> float:
    """Youden's J statistic: maximize sensitivity + specificity - 1."""
    fpr, tpr, thresholds = roc_curve(labels, probs)
    j_scores = tpr - fpr
    return float(thresholds[np.argmax(j_scores)])
