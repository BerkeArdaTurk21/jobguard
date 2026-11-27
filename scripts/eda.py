"""Quick exploratory checks on the prepared data, printed as plain text.

1. Empty-field rates per label (is a missing company profile a fraud signal?).
2. Token lengths with the DistilBERT tokenizer (how often is the 512-token limit hit?).
3. Leakage check: how many validation/test postings would have a near-copy in training
   if the data were split at random instead of by group.
4. The largest groups, to see what they contain.

Usage:
    uv run python scripts/eda.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

from jobguard import config
from jobguard.data import clean_field, normalize_for_dedup

MODEL_NAME = "distilbert-base-uncased"


def load_prepared() -> pd.DataFrame:
    parts = []
    for name in ("train", "val", "test"):
        part = pd.read_parquet(config.PROCESSED_DIR / f"{name}.parquet")
        part["split"] = name
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def empty_field_rates(df: pd.DataFrame) -> None:
    print("\n== Empty-field rate by label ==")
    rows = {}
    for name in config.TEXT_FIELDS:
        empty = df[name].map(clean_field) == ""
        rows[name] = empty.groupby(df[config.LABEL_COL]).mean().round(3)
    print(pd.DataFrame(rows).T.rename(columns={0: "real", 1: "fake"}))


def token_lengths(df: pd.DataFrame) -> None:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    lengths = np.array([len(ids) for ids in tokenizer(df["text"].tolist())["input_ids"]])
    print("\n== Token length (DistilBERT) ==")
    print(f"median {np.median(lengths):.0f}, 90th pct {np.percentile(lengths, 90):.0f}")
    for limit in (256, 512):
        share = (lengths > limit).mean()
        print(f"longer than {limit}: {share:.1%}")
    for label, name in ((0, "real"), (1, "fake")):
        part = lengths[df[config.LABEL_COL].to_numpy() == label]
        print(f"{name}: median {np.median(part):.0f}")


def random_split_leakage(df: pd.DataFrame, threshold: float = config.NEAR_DUP_THRESHOLD) -> None:
    """Share of held-out postings with a near-copy in training under a naive random split."""
    texts = df["text"].map(normalize_for_dedup)
    train_idx, held_idx = train_test_split(
        np.arange(len(df)),
        test_size=0.3,
        random_state=config.SEED,
        stratify=df[config.LABEL_COL],
    )
    vectorizer = TfidfVectorizer(sublinear_tf=True, dtype=np.float32).fit(texts)
    train_vec = vectorizer.transform(texts.iloc[train_idx])
    held_vec = vectorizer.transform(texts.iloc[held_idx])
    best = np.zeros(len(held_idx), dtype=np.float32)
    for start in range(0, len(held_idx), 1000):
        sims = (held_vec[start : start + 1000] @ train_vec.T).toarray()
        best[start : start + 1000] = sims.max(axis=1)
    leaked = best >= threshold
    labels = df[config.LABEL_COL].to_numpy()[held_idx]
    print("\n== Leakage under a naive random 70/30 split (after exact dedup) ==")
    print(f"held-out postings with a near-copy in train: {leaked.mean():.1%}")
    print(f"  among fake postings: {leaked[labels == 1].mean():.1%}")


def largest_groups(df: pd.DataFrame, n: int = 5) -> None:
    print(f"\n== {n} largest groups ==")
    sizes = df["group"].value_counts().head(n)
    for group, size in sizes.items():
        part = df[df["group"] == group]
        company = clean_field(part["company_profile"].iloc[0])[:70]
        print(
            f"group {group}: {size} rows, fake {part[config.LABEL_COL].sum()}, "
            f"split {part['split'].iloc[0]}, titles e.g. {part['title'].head(2).tolist()}, "
            f"company: {company!r}"
        )
    singles = (df["group"].value_counts() == 1).sum()
    print(f"groups of size 1: {singles}")


def main() -> None:
    df = load_prepared()
    print(f"rows: {len(df)}, fake: {df[config.LABEL_COL].sum()}")
    empty_field_rates(df)
    largest_groups(df)
    random_split_leakage(df)
    token_lengths(df)


if __name__ == "__main__":
    main()
