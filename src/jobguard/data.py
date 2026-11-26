"""Data preparation: clean the text fields, remove duplicates, group similar postings, split.

The order matters for honest evaluation:
1. exact duplicates are removed,
2. near-duplicates and postings of the same company are put into one group,
3. groups (not single rows) are assigned to train / validation / test.
A group never appears in two splits, so the model is never tested on a copy of a training posting.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold

from jobguard import config

# EMSCAD replaced real links, e-mails and phone numbers with hashed tokens like "#URL_86fd...#".
# Real postings pasted into the app contain the real values. Both are mapped to the same
# placeholder, so the model sees the same thing during training and in the app.
_MASKED_TOKENS = [
    (re.compile(r"#URL_[0-9a-f]+#"), " [URL] "),
    (re.compile(r"#EMAIL_[0-9a-f]+#"), " [EMAIL] "),
    (re.compile(r"#PHONE_[0-9a-f]+#"), " [PHONE] "),
]
_REAL_TOKENS = [
    (re.compile(r"https?://\S+|www\.\S+"), " [URL] "),
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"), " [EMAIL] "),
    (re.compile(r"\+?\d[\d\s().-]{7,}\d"), " [PHONE] "),
]
# HTML removal in EMSCAD glued sentences together ("our teamWe offer"). Put the space back.
_GLUED_WORDS = re.compile(r"(?<=[a-z])(?=[A-Z][a-z])")
_WHITESPACE = re.compile(r"\s+")


def clean_field(value: object) -> str:
    """Return a cleaned single-line string; missing values become an empty string."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    text = str(value)
    for pattern, placeholder in _MASKED_TOKENS + _REAL_TOKENS:
        text = pattern.sub(placeholder, text)
    text = _GLUED_WORDS.sub(" ", text)
    return _WHITESPACE.sub(" ", text).strip()


def build_text(fields: dict[str, object]) -> str:
    """Join the text fields into one model input with section markers.

    Used for the training data and for the app input, so both look the same.
    Example: "[TITLE] Data Analyst\n[COMPANY] [EMPTY]\n..."
    """
    parts = []
    for name in config.TEXT_FIELDS:
        value = clean_field(fields.get(name))
        parts.append(f"{config.FIELD_MARKERS[name]} {value or config.EMPTY_TOKEN}")
    return "\n".join(parts)


def normalize_for_dedup(text: str) -> str:
    """Lower-case text without placeholders, digits and punctuation, used only to find copies."""
    text = text.lower()
    text = re.sub(r"\[[a-z]+\]", " ", text)
    text = re.sub(r"[^a-z]+", " ", text)
    return _WHITESPACE.sub(" ", text).strip()


@dataclass
class PrepReport:
    """Numbers written to split_report.json, so every step can be checked later."""

    n_raw: int = 0
    n_exact_duplicates_removed: int = 0
    n_label_conflicts_removed: int = 0
    n_after_dedup: int = 0
    n_near_duplicate_pairs: int = 0
    n_groups: int = 0
    largest_group: int = 0
    splits: dict[str, dict[str, float]] = field(default_factory=dict)


def drop_exact_duplicates(df: pd.DataFrame, report: PrepReport) -> pd.DataFrame:
    """Keep one row per normalised text; drop texts that appear with both labels."""
    df = df.copy()
    df["_norm"] = df["text"].map(normalize_for_dedup)
    labels_per_text = df.groupby("_norm")[config.LABEL_COL].nunique()
    conflicting = labels_per_text[labels_per_text > 1].index
    n_conflict_rows = int(df["_norm"].isin(conflicting).sum())
    df = df[~df["_norm"].isin(conflicting)]
    before = len(df)
    df = df.drop_duplicates(subset="_norm", keep="first")
    report.n_label_conflicts_removed = n_conflict_rows
    report.n_exact_duplicates_removed = before - len(df)
    return df.drop(columns="_norm").reset_index(drop=True)


def near_duplicate_pairs(
    texts: list[str], threshold: float, chunk_size: int = 1000
) -> tuple[np.ndarray, np.ndarray]:
    """Return index pairs (i, j), i < j, whose TF-IDF cosine similarity is >= threshold.

    The vectoriser is fitted on all texts, but it is only used to find copies, never as a model
    feature, so it does not leak label information into training.
    """
    vectors = TfidfVectorizer(sublinear_tf=True, dtype=np.float32).fit_transform(texts)
    rows, cols = [], []
    for start in range(0, vectors.shape[0], chunk_size):
        block = (vectors[start : start + chunk_size] @ vectors.T).tocoo()
        keep = (block.data >= threshold) & (block.row + start < block.col)
        rows.append(block.row[keep] + start)
        cols.append(block.col[keep])
    return np.concatenate(rows), np.concatenate(cols)


def assign_groups(df: pd.DataFrame, threshold: float, report: PrepReport) -> np.ndarray:
    """Give every row a group id. Near-duplicates and same-company postings share a group."""
    n = len(df)
    texts = df["text"].map(normalize_for_dedup).tolist()
    dup_rows, dup_cols = near_duplicate_pairs(texts, threshold)
    report.n_near_duplicate_pairs = len(dup_rows)

    # Link every posting to the first posting with the same (non-empty) company profile.
    company = df["company_profile"].map(clean_field).map(normalize_for_dedup)
    has_company = company != ""
    first_index = company[has_company].groupby(company[has_company]).transform(lambda s: s.index[0])
    comp_rows = first_index.to_numpy()
    comp_cols = first_index.index.to_numpy()

    edge_rows = np.concatenate([dup_rows, comp_rows])
    edge_cols = np.concatenate([dup_cols, comp_cols])
    graph = coo_matrix((np.ones(len(edge_rows)), (edge_rows, edge_cols)), shape=(n, n))
    n_groups, groups = connected_components(graph, directed=False)

    report.n_groups = int(n_groups)
    report.largest_group = int(np.bincount(groups).max())
    return groups


def group_split(labels: np.ndarray, groups: np.ndarray, seed: int) -> np.ndarray:
    """Assign 'train' / 'val' / 'test' so that groups stay together and the fraud rate is kept."""
    folds = np.empty(len(labels), dtype=int)
    splitter = StratifiedGroupKFold(n_splits=config.N_FOLDS, shuffle=True, random_state=seed)
    for fold, (_, fold_idx) in enumerate(splitter.split(np.zeros(len(labels)), labels, groups)):
        folds[fold_idx] = fold
    split = np.where(folds < config.TRAIN_FOLDS, "train", "test")
    val_end = config.TRAIN_FOLDS + config.VAL_FOLDS
    split[(folds >= config.TRAIN_FOLDS) & (folds < val_end)] = "val"
    return split


def prepare(
    raw: pd.DataFrame,
    threshold: float = config.NEAR_DUP_THRESHOLD,
    seed: int = config.SEED,
) -> tuple[pd.DataFrame, PrepReport]:
    """Run the full preparation and return the data with 'text', 'group' and 'split' columns."""
    report = PrepReport(n_raw=len(raw))
    df = raw[[config.ID_COL, *config.TEXT_FIELDS, config.LABEL_COL]].copy()
    df["text"] = [build_text(row) for row in df[config.TEXT_FIELDS].to_dict("records")]

    df = drop_exact_duplicates(df, report)
    report.n_after_dedup = len(df)

    df["group"] = assign_groups(df, threshold, report)
    df["split"] = group_split(df[config.LABEL_COL].to_numpy(), df["group"].to_numpy(), seed)

    for name in ("train", "val", "test"):
        part = df[df["split"] == name]
        report.splits[name] = {
            "rows": len(part),
            "share": round(len(part) / len(df), 4),
            "fraud_rows": int(part[config.LABEL_COL].sum()),
            "fraud_rate": round(float(part[config.LABEL_COL].mean()), 4),
        }
    return df, report
