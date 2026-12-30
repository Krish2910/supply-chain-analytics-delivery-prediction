"""Model evaluation metrics, ROC curve, confusion matrix, and threshold analysis (NumPy only)."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np


def compute_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, int]:
    y_true = y_true.astype(int)
    y_pred = y_pred.astype(int)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    return {"tp": tp, "tn": tn, "fp": fp, "fn": fn}


def compute_roc_curve_and_auc(y_true: np.ndarray, y_prob: np.ndarray, n_points: int = 120) -> Tuple[List[float], List[float], float]:
    """Compute exact ROC-AUC via Mann-Whitney U / rank sum and sampled ROC curve points."""
    y_true = y_true.astype(int)
    y_prob = np.asarray(y_prob, dtype=np.float64)

    n_pos = int(np.sum(y_true == 1))
    n_neg = int(np.sum(y_true == 0))
    if n_pos == 0 or n_neg == 0:
        return [0.0, 1.0], [0.0, 1.0], 0.5

    # Exact ROC-AUC via sorting (handles ties by averaging)
    order = np.argsort(y_prob)
    y_sorted = y_true[order]
    p_sorted = y_prob[order]
    n = len(y_prob)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and p_sorted[j + 1] == p_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[i : j + 1] = avg_rank
        i = j + 1
    pos_rank_sum = float(np.sum(ranks[y_sorted == 1]))
    auc = (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)

    # Smooth sampled curve for interactive Plotly visualization
    thresholds = np.linspace(1.0, 0.0, n_points)
    fprs = []
    tprs = []
    for t in thresholds:
        pred = (y_prob >= t).astype(int)
        tp = np.sum((y_true == 1) & (pred == 1))
        fp = np.sum((y_true == 0) & (pred == 1))
        tprs.append(round(float(tp / n_pos), 4))
        fprs.append(round(float(fp / n_neg), 4))
    return fprs, tprs, round(float(auc), 4)


def evaluate_predictions(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> Dict:
    y_true = y_true.astype(int)
    y_pred = (y_prob >= threshold).astype(int)
    cm = compute_confusion_matrix(y_true, y_pred)
    tp, tn, fp, fn = cm["tp"], cm["tn"], cm["fp"], cm["fn"]
    total = tp + tn + fp + fn

    accuracy = (tp + tn) / total if total else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    fprs, tprs, auc = compute_roc_curve_and_auc(y_true, y_prob)

    return {
        "threshold": round(float(threshold), 2),
        "accuracy": round(float(accuracy), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1_score": round(float(f1), 4),
        "specificity": round(float(specificity), 4),
        "roc_auc": auc,
        "confusion_matrix": cm,
        "roc_curve": {"fpr": fprs, "tpr": tprs},
    }
