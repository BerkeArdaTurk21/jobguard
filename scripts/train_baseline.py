"""Train the TF-IDF + logistic regression baseline and pick its settings on validation.

Only train and validation data are used. The test set is evaluated once, at the end of the
project, for all models together.

Usage:
    uv run python scripts/train_baseline.py
Outputs:
    models/baseline.joblib            fitted pipeline (not committed)
    reports/baseline.json             grid results and validation metrics
    reports/figures/baseline_pr_val.png
"""

from __future__ import annotations

import itertools
import json
import time

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import PrecisionRecallDisplay  # noqa: E402

from jobguard import config  # noqa: E402
from jobguard.baseline import build_pipeline, top_terms  # noqa: E402
from jobguard.metrics import at_threshold, summarize, threshold_for_recall  # noqa: E402

C_VALUES = [0.3, 1.0, 3.0, 10.0]
NGRAM_MAX = [1, 2]


def main() -> None:
    train = pd.read_parquet(config.PROCESSED_DIR / "train.parquet")
    val = pd.read_parquet(config.PROCESSED_DIR / "val.parquet")
    y_train, y_val = train[config.LABEL_COL].to_numpy(), val[config.LABEL_COL].to_numpy()

    grid = []
    best = None
    for c, ngram_max in itertools.product(C_VALUES, NGRAM_MAX):
        start = time.perf_counter()
        pipeline = build_pipeline(c=c, ngram_max=ngram_max).fit(train["text"], y_train)
        scores = pipeline.predict_proba(val["text"])[:, 1]
        result = summarize(y_val, scores)
        row = {"C": c, "ngram_max": ngram_max, "seconds": round(time.perf_counter() - start, 1)}
        row |= {"val_pr_auc": result["pr_auc"], "val_best_f1": result["chosen"]["f1"]}
        grid.append(row)
        print(row)
        if best is None or result["pr_auc"] > best[0]["pr_auc"]:
            best = (result, pipeline, scores, row)

    result, pipeline, scores, row = best
    recall_85 = at_threshold(y_val, scores, threshold_for_recall(y_val, scores, 0.85))
    print("\nBest settings:", {"C": row["C"], "ngram_max": row["ngram_max"]})
    print(json.dumps(result, indent=2))
    print("At recall >= 0.85:", recall_85)
    terms = top_terms(pipeline)
    print("\nTop terms:\n", terms.to_string())

    config.PROJECT_ROOT.joinpath("models").mkdir(exist_ok=True)
    joblib.dump(pipeline, config.PROJECT_ROOT / "models" / "baseline.joblib")

    figures = config.PROJECT_ROOT / "reports" / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    report = {
        "model": "tfidf_logreg",
        "selected_on": "val_pr_auc",
        "best": {"C": row["C"], "ngram_max": row["ngram_max"]},
        "val": result,
        "val_at_recall_0.85": recall_85,
        "grid": grid,
        "top_fake_terms": terms["fake"]["term"].tolist(),
        "top_real_terms": terms["real"]["term"].tolist(),
    }
    (figures.parent / "baseline.json").write_text(json.dumps(report, indent=2))

    fig, ax = plt.subplots(figsize=(5, 4))
    PrecisionRecallDisplay.from_predictions(y_val, scores, name="TF-IDF + LR", ax=ax)
    ax.set_title("Validation precision-recall curve")
    fig.tight_layout()
    fig.savefig(figures / "baseline_pr_val.png", dpi=150)


if __name__ == "__main__":
    main()
