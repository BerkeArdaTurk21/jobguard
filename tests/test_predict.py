"""Unit tests for the explanation helpers (no model needed)."""

from jobguard.predict import split_units, without_unit


def test_split_units_splits_sentences_in_field_order():
    fields = {
        "title": "Data entry clerk",
        "description": "Earn money from home today. No experience needed at all!",
    }
    units = split_units(fields)
    assert units == [
        ("title", "Data entry clerk"),
        ("description", "Earn money from home today."),
        ("description", "No experience needed at all!"),
    ]


def test_split_units_skips_short_fragments_and_empty_fields():
    assert split_units({"title": "Hi.", "benefits": None}) == []


def test_without_unit_removes_only_that_sentence():
    fields = {"description": "First sentence is here. Second sentence is here."}
    shortened = without_unit(fields, ("description", "First sentence is here."))
    assert "First sentence" not in shortened["description"]
    assert "Second sentence is here." in shortened["description"]
