"""Two thresholds turn a fake-probability into three answers: low risk, not sure, high risk.

- high-risk threshold: the lowest score at which "fake" is still right at least `min_precision`
  of the time on validation data;
- low-risk threshold: the highest score that still keeps `min_recall` of the fake postings
  at or above it, so "low risk" hides at most 1 - min_recall of the fakes.
Scores in between are reported as "not sure" instead of a guess.
Both thresholds are chosen on the validation set only.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import precision_recall_curve

from jobguard.metrics import threshold_for_recall

LOW, UNSURE, HIGH = "low_risk", "not_sure", "high_risk"


def threshold_for_precision(y_true: np.ndarray, scores: np.ndarray, target: float) -> float:
    """Lowest threshold whose precision is at least `target` (finds the most fakes at that
    precision). Falls back to the highest threshold if the target is never reached."""
    precision, _, thresholds = precision_recall_curve(y_true, scores)
    ok = precision[:-1] >= target
    return float(thresholds[ok].min()) if ok.any() else float(thresholds.max())


def choose_thresholds(
    y_true: np.ndarray, scores: np.ndarray, min_precision: float = 0.8, min_recall: float = 0.85
) -> tuple[float, float]:
    """Return (low, high). If the two would cross, the not-sure zone is empty."""
    high = threshold_for_precision(y_true, scores, min_precision)
    low = min(threshold_for_recall(y_true, scores, min_recall), high)
    return low, high


def zone(score: float, low: float, high: float) -> str:
    if score >= high:
        return HIGH
    if score >= low:
        return UNSURE
    return LOW


def zone_report(y_true: np.ndarray, scores: np.ndarray, low: float, high: float) -> dict:
    """How many postings, and how many fakes, land in each zone."""
    y_true = np.asarray(y_true)
    zones = np.array([zone(s, low, high) for s in scores])
    report = {}
    for name in (LOW, UNSURE, HIGH):
        mask = zones == name
        report[name] = {
            "postings": int(mask.sum()),
            "share": round(float(mask.mean()), 4),
            "fakes": int(y_true[mask].sum()),
            "share_of_all_fakes": round(float(y_true[mask].sum() / max(1, y_true.sum())), 4),
        }
    return report
