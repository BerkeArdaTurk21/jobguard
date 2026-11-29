"""Error analysis on the validation set (the test set is not touched).

Questions:
1. Which fakes does the app miss (fake postings in the low-risk zone)?
2. Which real postings does it flag (real postings in the high-risk zone)?
3. Length shortcut: fakes are shorter (median 352 vs 511 tokens). Does the model just learn
   "short posting = fake"? Checked by scoring with length alone and by PR-AUC inside
   length buckets.
4. Empty company profile shortcut: 65.6% of fakes vs 17.2% of real postings have no
   company profile. Checked the same way, inside the two groups.

Usage:
    uv run python scripts/error_analysis.py
Outputs:
    reports/error_analysis.md
    reports/error_analysis.json
    reports/figures/score_vs_length.png
"""

from __future__ import annotations

import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score
from transformers import AutoTokenizer

from jobguard import config
from jobguard.data import clean_field
from jobguard.thresholds import HIGH, LOW, zone

MODELS_DIR = config.PROJECT_ROOT / "models"
REPORTS_DIR = config.PROJECT_ROOT / "reports"
LENGTH_BUCKETS = [(0, 256, "< 256"), (256, 512, "256-511"), (512, 10**9, ">= 512 (cut)")]
N_EXAMPLES = 10


def pr_auc_or_none(y: np.ndarray, scores: np.ndarray) -> float | None:
    """PR-AUC, or None when the group has no fakes (the metric is undefined then)."""
    if y.sum() == 0:
        return None
    return round(float(average_precision_score(y, scores)), 4)


def subgroup_table(df: pd.DataFrame, masks: dict[str, np.ndarray]) -> list[dict]:
    rows = []
    for name, mask in masks.items():
        part = df[mask]
        rows.append(
            {
                "group": name,
                "postings": int(mask.sum()),
                "fakes": int(part["y"].sum()),
                "fake_rate": round(float(part["y"].mean()), 4),
                "pr_auc": pr_auc_or_none(part["y"].to_numpy(), part["score"].to_numpy()),
                "base_rate_pr_auc": round(float(part["y"].mean()), 4),
            }
        )
    return rows


def examples(df: pd.DataFrame, n: int) -> list[dict]:
    rows = []
    for _, row in df.head(n).iterrows():
        rows.append(
            {
                "job_id": int(row[config.ID_COL]),
                "title": clean_field(row["title"])[:60],
                "score": round(float(row["score"]), 3),
                "tfidf": round(float(row["tfidf"]), 3),
                "distilbert": round(float(row["distilbert"]), 3),
                "tokens": int(row["tokens"]),
                "empty_fields": row["empty_fields"],
            }
        )
    return rows


def md_table(rows: list[dict]) -> str:
    if not rows:
        return "_none_\n"
    keys = list(rows[0])
    lines = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
    for row in rows:
        cells = ["-" if row[k] is None else str(row[k]).replace("|", "/") for k in keys]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    val = pd.read_parquet(config.PROCESSED_DIR / "val.parquet")
    thresholds = json.loads((MODELS_DIR / "thresholds.json").read_text())
    low, high = thresholds["low"], thresholds["high"]

    df = val.copy()
    df["y"] = df[config.LABEL_COL].astype(int)
    df["tfidf"] = joblib.load(MODELS_DIR / "baseline.joblib").predict_proba(df["text"])[:, 1]
    df["distilbert"] = np.load(MODELS_DIR / "val_scores_distilbert.npy")
    df["score"] = (df["tfidf"] + df["distilbert"]) / 2
    df["zone"] = [zone(s, low, high) for s in df["score"]]

    tokenizer = AutoTokenizer.from_pretrained(MODELS_DIR / "distilbert")
    df["tokens"] = [len(ids) for ids in tokenizer(df["text"].tolist())["input_ids"]]
    df["empty_fields"] = [
        ", ".join(f for f in config.TEXT_FIELDS if not clean_field(row[f])) or "-"
        for _, row in df.iterrows()
    ]
    no_company = np.array([not clean_field(value) for value in df["company_profile"]], dtype=bool)

    y = df["y"].to_numpy()
    tokens = df["tokens"].to_numpy()

    # 1-2. Missed fakes and false alarms.
    missed = df[(df["y"] == 1) & (df["zone"] == LOW)].sort_values("score")
    false_alarms = df[(df["y"] == 0) & (df["zone"] == HIGH)].sort_values("score", ascending=False)

    def profile(part: pd.DataFrame) -> dict:
        return {
            "count": len(part),
            "median_tokens": int(part["tokens"].median()) if len(part) else None,
            "no_company_share": round(
                float((part["company_profile"].map(clean_field) == "").mean()), 3
            )
            if len(part)
            else None,
        }

    fakes, reals = df[df["y"] == 1], df[df["y"] == 0]

    # 3. Length shortcut.
    length_only_pr_auc = round(float(average_precision_score(y, -tokens)), 4)
    rho_all = spearmanr(df["score"], tokens).statistic
    rho_fake = spearmanr(fakes["score"], fakes["tokens"]).statistic
    rho_real = spearmanr(reals["score"], reals["tokens"]).statistic
    length_rows = subgroup_table(
        df, {name: (tokens >= lo) & (tokens < hi) for lo, hi, name in LENGTH_BUCKETS}
    )

    # 4. Empty company profile shortcut.
    company_only_pr_auc = round(float(average_precision_score(y, no_company.astype(float))), 4)
    company_rows = subgroup_table(
        df, {"company profile empty": no_company, "company profile filled": ~no_company}
    )

    # Which model catches what the other misses (each model cut at 0.5).
    tfidf_hit = df["tfidf"] >= 0.5
    bert_hit = df["distilbert"] >= 0.5
    disagree = {
        "fakes caught by both": int(((df["y"] == 1) & tfidf_hit & bert_hit).sum()),
        "fakes caught only by TF-IDF": int(((df["y"] == 1) & tfidf_hit & ~bert_hit).sum()),
        "fakes caught only by DistilBERT": int(((df["y"] == 1) & ~tfidf_hit & bert_hit).sum()),
        "fakes missed by both": int(((df["y"] == 1) & ~tfidf_hit & ~bert_hit).sum()),
    }

    summary = {
        "thresholds": {"low": low, "high": high},
        "overall_pr_auc": round(float(average_precision_score(y, df["score"])), 4),
        "all_fakes": profile(fakes),
        "all_reals": profile(reals),
        "missed_fakes": profile(missed),
        "false_alarms": profile(false_alarms),
        "length": {
            "length_only_pr_auc": length_only_pr_auc,
            "spearman_score_vs_tokens": {
                "all": round(float(rho_all), 3),
                "fakes": round(float(rho_fake), 3),
                "reals": round(float(rho_real), 3),
            },
            "buckets": length_rows,
        },
        "company_profile": {"empty_flag_only_pr_auc": company_only_pr_auc, "groups": company_rows},
        "model_agreement_at_0.5": disagree,
        "missed_examples": examples(missed, N_EXAMPLES),
        "false_alarm_examples": examples(false_alarms, N_EXAMPLES),
    }
    (REPORTS_DIR / "error_analysis.json").write_text(json.dumps(summary, indent=2))

    # Figure: score against token length, by class.
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.scatter(reals["tokens"], reals["score"], s=6, alpha=0.25, label="real", color="#4c72b0")
    ax.scatter(fakes["tokens"], fakes["score"], s=14, alpha=0.8, label="fake", color="#dd5555")
    ax.axhline(high, ls="--", lw=1, color="black", label=f"high risk ({high:.2f})")
    ax.axhline(low, ls=":", lw=1, color="black", label=f"low risk ({low:.2f})")
    ax.axvline(512, lw=1, color="grey")
    ax.set_xscale("log")
    ax.set_xlabel("tokens in model input (log scale; grey line = 512 cut)")
    ax.set_ylabel("risk score (average of two models)")
    ax.set_title("Validation: risk score vs posting length")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "figures" / "score_vs_length.png", dpi=150)

    md = [
        "# Error analysis (validation set)\n",
        "Generated by `scripts/error_analysis.py`. Scorer: average of TF-IDF + LR and DistilBERT. "
        f"Thresholds: low risk < {low:.3f} <= not sure < {high:.3f} <= high risk. "
        f"Validation PR-AUC {summary['overall_pr_auc']}. The test set is not used here.\n",
        "## 1. Missed fakes (fake, but low risk)\n",
        f"{len(missed)} of {len(fakes)} fakes. Median length {profile(missed)['median_tokens']} "
        f"tokens (all fakes: {profile(fakes)['median_tokens']}); empty company profile in "
        f"{profile(missed)['no_company_share']:.0%} (all fakes: "
        f"{profile(fakes)['no_company_share']:.0%}).\n",
        md_table(summary["missed_examples"]),
        "## 2. False alarms (real, but high risk)\n",
        f"{len(false_alarms)} of {len(reals)} real postings. Median length "
        f"{profile(false_alarms)['median_tokens']} tokens (all real: "
        f"{profile(reals)['median_tokens']}); empty company profile in "
        f"{profile(false_alarms)['no_company_share']:.0%} (all real: "
        f"{profile(reals)['no_company_share']:.0%}).\n",
        md_table(summary["false_alarm_examples"]),
        "## 3. Length shortcut\n",
        f"- Scoring by length alone (shorter = riskier): PR-AUC **{length_only_pr_auc}** "
        f"(model: {summary['overall_pr_auc']}; random: {y.mean():.3f}).\n"
        f"- Spearman correlation of score with length: all {rho_all:.3f}, inside fakes "
        f"{rho_fake:.3f}, inside real postings {rho_real:.3f}.\n"
        "- PR-AUC inside length buckets (if the model only used length, it would be close to "
        "the base rate inside each bucket):\n",
        md_table(length_rows),
        "![score vs length](figures/score_vs_length.png)\n",
        "## 4. Empty company profile shortcut\n",
        f'- Flag "company profile empty" alone: PR-AUC **{company_only_pr_auc}**.\n'
        "- PR-AUC inside the two groups:\n",
        md_table(company_rows),
        "## 5. Which model catches what (each model at 0.5)\n",
        md_table([{"case": k, "fakes": v} for k, v in disagree.items()]),
    ]
    (REPORTS_DIR / "error_analysis.md").write_text("\n".join(md), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if "examples" not in k}, indent=2))


if __name__ == "__main__":
    main()
