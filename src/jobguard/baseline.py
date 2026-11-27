"""Classical baseline: TF-IDF word features + logistic regression.

It answers the question "what does deep learning add?": DistilBERT has to beat this.
"""

from __future__ import annotations

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


def build_pipeline(c: float = 1.0, ngram_max: int = 2) -> Pipeline:
    """TF-IDF is fitted inside the pipeline, so it only ever sees the training texts.

    class_weight="balanced" makes a mistake on a fake posting cost about 21 times more than
    a mistake on a real one (the inverse of the class frequencies), so the model does not
    simply predict "real" for everything.
    """
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, ngram_max),
                    min_df=2,
                    max_df=0.9,
                    sublinear_tf=True,
                    max_features=200_000,
                ),
            ),
            (
                "clf",
                LogisticRegression(C=c, class_weight="balanced", max_iter=3000, solver="liblinear"),
            ),
        ]
    )


def top_terms(pipeline: Pipeline, n: int = 20) -> pd.DataFrame:
    """Words and word pairs with the largest positive (fake) and negative (real) weights."""
    names = pipeline.named_steps["tfidf"].get_feature_names_out()
    weights = pipeline.named_steps["clf"].coef_[0]
    table = pd.DataFrame({"term": names, "weight": weights}).sort_values("weight")
    fake = table.tail(n).iloc[::-1].reset_index(drop=True)
    real = table.head(n).reset_index(drop=True)
    return pd.concat({"fake": fake, "real": real}, axis=1)
