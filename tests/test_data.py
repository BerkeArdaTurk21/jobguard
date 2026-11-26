"""Unit tests for the data preparation on small hand-made examples."""

import numpy as np
import pandas as pd

from jobguard import config
from jobguard.data import (
    PrepReport,
    build_text,
    clean_field,
    drop_exact_duplicates,
    group_split,
    normalize_for_dedup,
    prepare,
)


def test_clean_field_handles_missing_values():
    assert clean_field(None) == ""
    assert clean_field(float("nan")) == ""
    assert clean_field("   ") == ""


def test_clean_field_maps_masked_and_real_contacts_to_same_placeholder():
    masked = clean_field("Apply at #URL_86fd830a# or #EMAIL_0b13a2cf#")
    real = clean_field("Apply at https://example.com/jobs or hr@example.com")
    assert masked == real == "Apply at [URL] or [EMAIL]"


def test_clean_field_splits_glued_sentences():
    assert clean_field("a great teamWe offer") == "a great team We offer"


def test_build_text_marks_empty_fields():
    text = build_text({"title": "Data Analyst", "description": "Analyse data."})
    assert "[TITLE] Data Analyst" in text
    assert f"[COMPANY] {config.EMPTY_TOKEN}" in text
    # Description is the last field, so truncation only cuts the description.
    assert text.splitlines()[-1] == "[DESCRIPTION] Analyse data."


def test_normalize_for_dedup_ignores_case_digits_and_placeholders():
    a = normalize_for_dedup("[TITLE] Sales Rep 2 [URL]")
    b = normalize_for_dedup("[TITLE] sales rep 15!")
    assert a == b == "sales rep"


def test_drop_exact_duplicates_removes_copies_and_label_conflicts():
    df = pd.DataFrame(
        {
            "text": ["job a", "JOB A", "job b", "job b", "job c"],
            config.LABEL_COL: [0, 0, 0, 1, 1],
        }
    )
    report = PrepReport()
    out = drop_exact_duplicates(df, report)
    assert sorted(out["text"]) == ["job a", "job c"]
    assert report.n_label_conflicts_removed == 2
    assert report.n_exact_duplicates_removed == 1


def test_group_split_keeps_groups_together():
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(200), 5)
    labels = np.repeat(rng.random(200) < 0.1, 5).astype(int)
    split = group_split(labels, groups, seed=0)
    for g in np.unique(groups):
        assert len(set(split[groups == g])) == 1
    assert set(split) == {"train", "val", "test"}


def _letters(i: int) -> str:
    """Turn a number into a short letter code (digits are removed by the normaliser)."""
    return chr(97 + i % 26) + chr(97 + i // 26 % 26) + chr(97 + i // 676 % 26)


def _fake_raw(n: int = 400) -> pd.DataFrame:
    """Random postings without company profiles, plus one near-copy of posting 0."""
    rng = np.random.default_rng(1)
    words = [f"word{_letters(i)}" for i in range(2000)]
    rows = []
    for i in range(n):
        rows.append(
            {
                config.ID_COL: i,
                "title": f"Job {_letters(i)}",
                "company_profile": "",
                "requirements": "",
                "benefits": None,
                "description": " ".join(rng.choice(words, size=40)),
                config.LABEL_COL: int(i % 10 == 0),
            }
        )
    near_copy = dict(rows[0])
    near_copy[config.ID_COL] = n
    near_copy["description"] = rows[0]["description"] + " extra"
    rows.append(near_copy)
    return pd.DataFrame(rows)


def test_prepare_puts_near_duplicates_in_same_group_and_split():
    df, report = prepare(_fake_raw())
    original = df[df[config.ID_COL] == 0].iloc[0]
    near_copy = df[df[config.ID_COL] == 400].iloc[0]
    assert original["group"] == near_copy["group"]
    assert original["split"] == near_copy["split"]
    assert report.n_near_duplicate_pairs == 1
    assert sum(s["rows"] for s in report.splits.values()) == len(df)


def test_prepare_groups_postings_of_the_same_company():
    raw = _fake_raw()
    raw.loc[[5, 77], "company_profile"] = "Acme Corp builds rockets."
    df, _ = prepare(raw)
    group_5 = df.loc[df[config.ID_COL] == 5, "group"].iloc[0]
    group_77 = df.loc[df[config.ID_COL] == 77, "group"].iloc[0]
    assert group_5 == group_77
