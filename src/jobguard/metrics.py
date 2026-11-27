"""Evaluation metrics for an imbalanced binary task (about 4.5% fake postings).

Accuracy is not used: a model that calls every posting "real" would already get about 95.5%.
The main number is PR-AUC (average precision), which only looks at how well fake postings
are ranked above real ones.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
)


def at_threshold(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, float]:
    """Precision, recall and F1 of the fake class when 'fake' means score >= threshold."""
    y_pred = (scores >= threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )
    return {
        "threshold": round(float(threshold), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
    }


def best_f1_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Threshold with the highest F1 on the given data (use validation data only)."""
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    # The last precision/recall pair has no threshold, so it is skipped.
    return float(thresholds[np.argmax(f1[:-1])])


def threshold_for_recall(y_true: np.ndarray, scores: np.ndarray, target: float) -> float:
    """Highest threshold that still finds at least `target` of the fake postings."""
    _, recall, thresholds = precision_recall_curve(y_true, scores)
    ok = recall[:-1] >= target
    return float(thresholds[ok].max()) if ok.any() else float(thresholds.min())


def summarize(
    y_true: np.ndarray, scores: np.ndarray, threshold: float | None = None
) -> dict[str, object]:
    """All numbers reported for one model on one split.

    If `threshold` is None, the best-F1 threshold of this split is used. That is fine on the
    validation set; on the test set, pass the threshold chosen on validation.
    """
    y_true = np.asarray(y_true)
    scores = np.asarray(scores)
    if threshold is None:
        threshold = best_f1_threshold(y_true, scores)
    return {
        "n": int(len(y_true)),
        "n_fake": int(y_true.sum()),
        "pr_auc": round(float(average_precision_score(y_true, scores)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, scores)), 4),
        "chosen": at_threshold(y_true, scores, threshold),
        "at_0.5": at_threshold(y_true, scores, 0.5),
    }
