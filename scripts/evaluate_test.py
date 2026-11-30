"""One-time evaluation on the held-out test set.

Everything was chosen on validation before this runs: the models, the scorer (average of the two
models) and the two thresholds. The test set only measures them. The script refuses to run a
second time (reports/test_results.json exists) unless --force is given, so the test numbers are
not tuned by repeated looks.

Usage:
    uv run python scripts/evaluate_test.py
Outputs:
    reports/test_results.json   PR-AUC per scorer, zones and precision/recall at the thresholds
    reports/test_results.md     the same as a table
    models/test_scores.npz      test scores per scorer (reused by the CV matching index)
"""

from __future__ import annotations

import argparse
import json

import joblib
import numpy as np
import pandas as pd
import torch

from jobguard import config
from jobguard.metrics import at_threshold
from jobguard.thresholds import zone_report
from jobguard.transformer import load_model_and_tokenizer, make_loader, predict_scores

MODELS_DIR = config.PROJECT_ROOT / "models"
REPORTS_DIR = config.PROJECT_ROOT / "reports"
RESULTS = REPORTS_DIR / "test_results.json"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="run again although results exist")
    args = parser.parse_args()
    if RESULTS.exists() and not args.force:
        raise SystemExit(f"{RESULTS} exists: the test set was already evaluated once.")

    test = pd.read_parquet(config.PROCESSED_DIR / "test.parquet")
    y = test[config.LABEL_COL].to_numpy()
    thresholds = json.loads((MODELS_DIR / "thresholds.json").read_text())

    tfidf = joblib.load(MODELS_DIR / "baseline.joblib").predict_proba(test["text"])[:, 1]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer = load_model_and_tokenizer(str(MODELS_DIR / "distilbert"))
    model.to(device)
    loader = make_loader(test["text"], None, tokenizer, batch_size=32, shuffle=False)
    distilbert = predict_scores(model, loader, device)
    scorers = {"tfidf_logreg": tfidf, "distilbert": distilbert, "average": (tfidf + distilbert) / 2}
    np.savez(MODELS_DIR / "test_scores.npz", job_id=test[config.ID_COL].to_numpy(), **scorers)

    from sklearn.metrics import average_precision_score, roc_auc_score

    low, high = thresholds["low"], thresholds["high"]
    average = scorers["average"]
    results = {
        "n": int(len(y)),
        "n_fake": int(y.sum()),
        "scorers": {
            name: {
                "pr_auc": round(float(average_precision_score(y, s)), 4),
                "roc_auc": round(float(roc_auc_score(y, s)), 4),
                "at_0.5": at_threshold(y, s, 0.5),
            }
            for name, s in scorers.items()
        },
        "thresholds_from_validation": {"low": low, "high": high},
        "high_risk_zone": at_threshold(y, average, high),
        "recall_above_low": round(float((average[y == 1] >= low).mean()), 4),
        "zones": zone_report(y, average, low, high),
    }
    RESULTS.write_text(json.dumps(results, indent=2))

    rows = [
        f"| {name} | {r['pr_auc']} | {r['roc_auc']} | {r['at_0.5']['precision']} | "
        f"{r['at_0.5']['recall']} | {r['at_0.5']['f1']} |"
        for name, r in results["scorers"].items()
    ]
    z = results["zones"]
    md = "\n".join(
        [
            "# Test-set results (evaluated once)\n",
            f"{results['n']} postings, {results['n_fake']} fake. Models, scorer and thresholds "
            "were all chosen on validation before this run.\n",
            "| Scorer | PR-AUC | ROC-AUC | Precision @0.5 | Recall @0.5 | F1 @0.5 |",
            "|---|---|---|---|---|---|",
            *rows,
            "",
            "App scorer (average) with the validation thresholds "
            f"(low {low:.3f}, high {high:.3f}):\n",
            "| Zone | Postings | Share | Fakes | Share of all fakes |",
            "|---|---|---|---|---|",
            *[
                f"| {name} | {v['postings']} | {v['share']:.1%} | {v['fakes']} | "
                f"{v['share_of_all_fakes']:.1%} |"
                for name, v in z.items()
            ],
            "",
            f"- Precision in the high-risk zone: {results['high_risk_zone']['precision']} "
            "(target on validation: 0.80).",
            f"- Share of fakes above the low-risk threshold: {results['recall_above_low']:.1%} "
            "(target on validation: 85%).",
        ]
    )
    (REPORTS_DIR / "test_results.md").write_text(md + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in results.items() if k != "zones"}, indent=2))
    print(json.dumps(results["zones"], indent=2))


if __name__ == "__main__":
    main()
