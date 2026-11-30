"""Build the posting pool for CV matching: validation + test postings, their embeddings and
their fraud risk.

Only held-out postings are used: on training postings the models have seen the answer, so
their risk scores would look better than they are. Risk scores are the app's scorer (average
of TF-IDF and DistilBERT); test scores come from the one-time test evaluation.

Usage (after scripts/evaluate_test.py):
    uv run python scripts/build_cv_index.py
Outputs:
    models/cv_index/postings.parquet   title, location, snippet, risk score, dataset label
    models/cv_index/embeddings.npy     one L2-normalised MiniLM vector per posting
"""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
import torch

from jobguard import config
from jobguard.cv_match import Embedder
from jobguard.data import clean_field

MODELS_DIR = config.PROJECT_ROOT / "models"
OUT_DIR = MODELS_DIR / "cv_index"
EXTRA_COLUMNS = ["location", "employment_type", "industry", "function"]


def main() -> None:
    val = pd.read_parquet(config.PROCESSED_DIR / "val.parquet")
    val_tfidf = joblib.load(MODELS_DIR / "baseline.joblib").predict_proba(val["text"])[:, 1]
    val["score"] = (val_tfidf + np.load(MODELS_DIR / "val_scores_distilbert.npy")) / 2

    test = pd.read_parquet(config.PROCESSED_DIR / "test.parquet")
    saved = np.load(MODELS_DIR / "test_scores.npz")
    assert (saved["job_id"] == test[config.ID_COL].to_numpy()).all(), "test order changed"
    test["score"] = saved["average"]

    pool = pd.concat([val, test], ignore_index=True)
    raw = pd.read_csv(config.RAW_CSV, usecols=[config.ID_COL, *EXTRA_COLUMNS])
    pool = pool.merge(raw, on=config.ID_COL, how="left")

    titles = pool["title"].map(clean_field)
    descriptions = pool["description"].map(clean_field)
    texts = (titles + ". " + descriptions).tolist()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    embeddings = Embedder(device=device).encode(texts, batch_size=64)

    out = pd.DataFrame(
        {
            "job_id": pool[config.ID_COL],
            "title": titles,
            **{column: pool[column].fillna("").astype(str) for column in EXTRA_COLUMNS},
            "snippet": descriptions.str.slice(0, 280),
            "score": pool["score"].astype(float),
            "label": pool[config.LABEL_COL].map({0: "real", 1: "fake"}),
        }
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUT_DIR / "postings.parquet", index=False)
    np.save(OUT_DIR / "embeddings.npy", embeddings)
    n_fake = int((out["label"] == "fake").sum())
    print(f"{len(out)} postings ({n_fake} fake), embeddings {embeddings.shape}")


if __name__ == "__main__":
    main()
