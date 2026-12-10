"""Metrics for a rare-event classifier.

Accuracy is useless here (predicting "never fraud" is >99% accurate), so we report
PR-AUC (average precision) plus precision/recall at the chosen decision threshold.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def threshold_for_precision(y_true, scores, target_precision: float = 0.90) -> float:
    """Lowest threshold whose precision reaches the target (= highest recall at that precision).

    Falls back to the threshold with the best F1 if the target precision is never reached.
    """
    y_true = np.asarray(y_true)
    scores = np.asarray(scores)
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    # precision/recall have one more element than thresholds (the final point has no threshold)
    precision, recall = precision[:-1], recall[:-1]
    meets_target = np.where(precision >= target_precision)[0]
    if len(meets_target) > 0:
        best = meets_target[np.argmax(recall[meets_target])]
        return float(thresholds[best])
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    return float(thresholds[int(np.argmax(f1))])


def evaluate_scores(y_true, scores, threshold: float) -> dict[str, float]:
    """All the numbers we report for one data split."""
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores)
    y_pred = (scores >= threshold).astype(int)
    has_both_classes = len(np.unique(y_true)) == 2
    return {
        "pr_auc": float(average_precision_score(y_true, scores))
        if has_both_classes
        else float("nan"),
        "roc_auc": float(roc_auc_score(y_true, scores)) if has_both_classes else float("nan"),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "threshold": float(threshold),
        "rows": int(len(y_true)),
        "fraud_rate": float(y_true.mean()) if len(y_true) else 0.0,
        "flagged_rate": float(y_pred.mean()) if len(y_pred) else 0.0,
    }
