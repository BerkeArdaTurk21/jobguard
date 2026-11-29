"""Choose the low-risk / high-risk thresholds on validation data for three scorers:
the TF-IDF baseline, DistilBERT, and their average. The scorer with the best validation PR-AUC
is used by the app.

Usage:
    uv run python scripts/choose_thresholds.py
Outputs:
    models/thresholds.json   chosen scorer and thresholds (read by the app; not committed)
    reports/thresholds.json  all three scorers, thresholds and zone shares
"""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from jobguard import config
from jobguard.thresholds import choose_thresholds, zone_report

MIN_PRECISION = 0.8
MIN_RECALL = 0.85
MODELS_DIR = config.PROJECT_ROOT / "models"


def main() -> None:
    val = pd.read_parquet(config.PROCESSED_DIR / "val.parquet")
    y_val = val[config.LABEL_COL].to_numpy()
    baseline = joblib.load(MODELS_DIR / "baseline.joblib").predict_proba(val["text"])[:, 1]
    distilbert = np.load(MODELS_DIR / "val_scores_distilbert.npy")
    scorers = {
        "tfidf_logreg": baseline,
        "distilbert": distilbert,
        "average": (baseline + distilbert) / 2,
    }

    results = {}
    exact = {}
    for name, scores in scorers.items():
        low, high = choose_thresholds(y_val, scores, MIN_PRECISION, MIN_RECALL)
        # Each threshold sits exactly on one posting's score, so the app must use the full
        # value: rounding the low threshold up by 1e-7 once pushed one fake into "low risk".
        exact[name] = (float(low), float(high))
        results[name] = {
            "val_pr_auc": round(float(average_precision_score(y_val, scores)), 4),
            "low": round(low, 6),
            "high": round(high, 6),
            "zones": zone_report(y_val, scores, low, high),
        }
        print(name, json.dumps(results[name], indent=2))

    best = max(results, key=lambda name: results[name]["val_pr_auc"])
    chosen = {
        "scorer": best,
        "low": exact[best][0],
        "high": exact[best][1],
        "min_precision": MIN_PRECISION,
        "min_recall": MIN_RECALL,
        "chosen_on": "validation PR-AUC",
    }
    print("\nChosen:", chosen)
    (MODELS_DIR / "thresholds.json").write_text(json.dumps(chosen, indent=2))
    report = {"chosen": chosen, "scorers": results}
    (config.PROJECT_ROOT / "reports" / "thresholds.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
