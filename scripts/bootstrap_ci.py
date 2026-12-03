"""95% bootstrap intervals for PR-AUC on validation and test.

Descriptive only: it reuses the saved scores (models/test_scores.npz from the one-time test run,
models/val_scores_distilbert.npy) and chooses nothing, so the "test set once" rule still holds.
Resampling is done by group (the same groups as the split), because near-copies of a posting
are not independent examples.

Usage:
    uv run python scripts/bootstrap_ci.py
Outputs:
    reports/bootstrap_ci.json
    reports/bootstrap_ci.md
"""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from jobguard import config

MODELS_DIR = config.PROJECT_ROOT / "models"
REPORTS_DIR = config.PROJECT_ROOT / "reports"
N_RESAMPLES = 2000


def group_bootstrap(
    y: np.ndarray, scores: dict[str, np.ndarray], groups: np.ndarray, rng: np.random.Generator
) -> dict[str, np.ndarray]:
    """PR-AUC of every scorer on N_RESAMPLES group-level resamples (same resamples for all)."""
    unique, inverse = np.unique(groups, return_inverse=True)
    rows_of_group = [np.flatnonzero(inverse == g) for g in range(len(unique))]
    out = {name: np.empty(N_RESAMPLES) for name in scores}
    for i in range(N_RESAMPLES):
        picked = rng.integers(0, len(unique), len(unique))
        idx = np.concatenate([rows_of_group[g] for g in picked])
        for name, s in scores.items():
            out[name][i] = average_precision_score(y[idx], s[idx])
    return out


def summarize(y: np.ndarray, scores: dict[str, np.ndarray], boot: dict[str, np.ndarray]) -> dict:
    result = {}
    for name, s in scores.items():
        low, high = np.percentile(boot[name], [2.5, 97.5])
        result[name] = {
            "pr_auc": round(float(average_precision_score(y, s)), 4),
            "ci95": [round(float(low), 4), round(float(high), 4)],
        }
    for other in ("tfidf_logreg", "distilbert"):
        diff = boot["average"] - boot[other]
        low, high = np.percentile(diff, [2.5, 97.5])
        result[f"average_minus_{other}"] = {
            "ci95": [round(float(low), 4), round(float(high), 4)],
            "share_above_zero": round(float((diff > 0).mean()), 4),
        }
    return result


def main() -> None:
    rng = np.random.default_rng(config.SEED)

    val = pd.read_parquet(config.PROCESSED_DIR / "val.parquet")
    y_val = val[config.LABEL_COL].to_numpy()
    tfidf_val = joblib.load(MODELS_DIR / "baseline.joblib").predict_proba(val["text"])[:, 1]
    bert_val = np.load(MODELS_DIR / "val_scores_distilbert.npy")
    val_scores = {
        "tfidf_logreg": tfidf_val,
        "distilbert": bert_val,
        "average": (tfidf_val + bert_val) / 2,
    }

    test = pd.read_parquet(config.PROCESSED_DIR / "test.parquet")
    saved = np.load(MODELS_DIR / "test_scores.npz")
    if not np.array_equal(saved["job_id"], test[config.ID_COL].to_numpy()):
        raise SystemExit("models/test_scores.npz does not match test.parquet row order.")
    y_test = test[config.LABEL_COL].to_numpy()
    test_scores = {name: saved[name] for name in ("tfidf_logreg", "distilbert", "average")}

    results = {"n_resamples": N_RESAMPLES, "resampled_by": "group", "seed": config.SEED}
    for split, y, scores, groups in (
        ("validation", y_val, val_scores, val["group"].to_numpy()),
        ("test", y_test, test_scores, test["group"].to_numpy()),
    ):
        boot = group_bootstrap(y, scores, groups, rng)
        results[split] = summarize(y, scores, boot)
    (REPORTS_DIR / "bootstrap_ci.json").write_text(json.dumps(results, indent=2))

    def row(name: str) -> str:
        v, t = results["validation"][name], results["test"][name]
        return (
            f"| {name} | {v['pr_auc']} [{v['ci95'][0]}, {v['ci95'][1]}] | "
            f"{t['pr_auc']} [{t['ci95'][0]}, {t['ci95'][1]}] |"
        )

    def diff_row(other: str) -> str:
        key = f"average_minus_{other}"
        v, t = results["validation"][key], results["test"][key]
        return (
            f"| average - {other} | [{v['ci95'][0]}, {v['ci95'][1]}] "
            f"({v['share_above_zero']:.0%} > 0) | [{t['ci95'][0]}, {t['ci95'][1]}] "
            f"({t['share_above_zero']:.0%} > 0) |"
        )

    md = "\n".join(
        [
            "# PR-AUC with 95% bootstrap intervals\n",
            f"{N_RESAMPLES} resamples by group (seed {config.SEED}). Descriptive only: saved "
            "scores are reused and nothing is chosen, so the test set is still used once.\n",
            "| Scorer | Validation PR-AUC [95% CI] | Test PR-AUC [95% CI] |",
            "|---|---|---|",
            *[row(n) for n in ("tfidf_logreg", "distilbert", "average")],
            "",
            "Paired difference (same resamples for both scorers):\n",
            "| Difference | Validation 95% CI | Test 95% CI |",
            "|---|---|---|",
            diff_row("tfidf_logreg"),
            diff_row("distilbert"),
        ]
    )
    (REPORTS_DIR / "bootstrap_ci.md").write_text(md + "\n", encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
