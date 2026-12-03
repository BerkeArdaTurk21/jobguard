"""Checks on the real processed split: no group and no identical text in two parts.

Skipped when data/processed/ does not exist (the data is not committed).
"""

import pandas as pd
import pytest

from jobguard import config
from jobguard.data import normalize_for_dedup

PARTS = ("train", "val", "test")
paths = {p: config.PROCESSED_DIR / f"{p}.parquet" for p in PARTS}
pytestmark = pytest.mark.skipif(
    not all(path.exists() for path in paths.values()), reason="processed data not available"
)


@pytest.fixture(scope="module")
def parts() -> dict[str, pd.DataFrame]:
    return {p: pd.read_parquet(path) for p, path in paths.items()}


@pytest.mark.parametrize(("a", "b"), [("train", "val"), ("train", "test"), ("val", "test")])
def test_no_group_in_two_parts(parts, a, b):
    shared = set(parts[a]["group"]) & set(parts[b]["group"])
    assert not shared, f"{len(shared)} groups appear in both {a} and {b}"


@pytest.mark.parametrize(("a", "b"), [("train", "val"), ("train", "test"), ("val", "test")])
def test_no_identical_text_in_two_parts(parts, a, b):
    texts_a = set(parts[a]["text"].map(normalize_for_dedup))
    texts_b = set(parts[b]["text"].map(normalize_for_dedup))
    shared = texts_a & texts_b
    assert not shared, f"{len(shared)} identical texts appear in both {a} and {b}"


def test_every_part_has_fakes(parts):
    for name, df in parts.items():
        assert df[config.LABEL_COL].sum() > 0, f"{name} has no fake postings"
