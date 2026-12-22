"""Tests for the app's input checks and display helpers (no model needed)."""

import json

from jobguard import config
from jobguard.app_logic import (
    MAX_FIELD_CHARS,
    finding_text,
    highlighted_posting,
    notices,
    validate,
    verdict_html,
    zone_badge_html,
)

ENGLISH = (
    "We are looking for a data entry clerk to join our team in the city office. You will "
    "work with the sales team and update our records every day of the week."
)


def test_valid_english_posting_has_no_errors():
    assert validate({"description": ENGLISH}) == []


def test_empty_description_is_rejected():
    errors = validate({"title": "Clerk", "description": "   "})
    assert len(errors) == 1 and "required" in errors[0]


def test_short_description_is_rejected():
    errors = validate({"description": "Earn money from home today."})
    assert "too short" in errors[0]


def test_non_english_text_is_rejected():
    turkish = (
        "Şirketimiz için deneyimli bir muhasebe uzmanı arıyoruz. Aday en az üç yıl deneyimli "
        "olmalı, Excel bilmeli, takım çalışmasına yatkın olmalı ve İstanbul ofisinde tam "
        "zamanlı çalışabilmeli."
    )
    errors = validate({"description": turkish})
    assert any("English" in e for e in errors)


def test_very_long_field_is_rejected():
    errors = validate({"description": ENGLISH + " word" * (MAX_FIELD_CHARS // 4)})
    assert any("longer than" in e for e in errors)


def test_notices_list_empty_fields_and_truncation():
    notes = notices({"title": "Clerk", "description": ENGLISH}, n_tokens=700, max_tokens=512)
    assert any("Company profile" in n for n in notes)
    assert any("700 tokens" in n for n in notes)


def test_notice_for_filled_company_profile_mentions_known_limit():
    fields = {"company_profile": "A real company since 1990.", "description": ENGLISH}
    assert any("Known limit" in n for n in notices(fields, 100, 512))


def test_highlighted_posting_marks_risky_sentence_and_keeps_short_ones():
    fields = {"title": "Driver", "description": "Earn money from home today. Call us now."}
    reasons = [
        {"field": "description", "sentence": "Earn money from home today.", "risk_drop": 0.2}
    ]
    page = highlighted_posting(fields, reasons)
    expected = (
        '<mark class="jg-up" title="raises the risk by 0.200">Earn money from home today.</mark>'
    )
    assert expected in page
    assert "Driver" in page  # shorter than the explanation's minimum, still shown
    assert "Call us now." in page and "Call us now.</mark>" not in page


def test_highlighted_posting_escapes_html():
    page = highlighted_posting({"description": "<script>alert(1)</script> Apply now."}, [])
    assert "<script>" not in page and "&lt;script&gt;" in page


def test_zone_badge_uses_zone_name():
    high, low = zone_badge_html(0.9, 0.1, 0.4), zone_badge_html(0.05, 0.1, 0.4)
    assert "High risk" in high and "0.90" in high and "jg-high_risk" in high
    assert "jg-low_risk" in low


def test_highlighted_posting_shows_a_signed_figure_for_every_checked_line():
    fields = {"description": "Pay the fee first today. We are a registered company. Call us."}
    reasons = [
        {"field": "description", "sentence": "Pay the fee first today.", "risk_drop": 0.25},
        {"field": "description", "sentence": "We are a registered company.", "risk_drop": -0.004},
    ]
    page = highlighted_posting(fields, reasons)
    assert ">+0.250</span>" in page
    assert ">−0.004</span>" in page and page.count("<mark") == 1  # too small to be marked
    assert '<span class="jg-figure"></span>' in page  # "Call us." was not checked


def test_highlighted_posting_names_empty_fields():
    page = highlighted_posting({"title": "Driver"}, [])
    assert page.count("Left empty in this posting") == 4


def test_finding_text_counts_marked_lines():
    assert "No single line" in finding_text([{"risk_drop": 0.001}])
    reasons = [{"risk_drop": 0.2}, {"risk_drop": 0.05}, {"risk_drop": -0.03}]
    assert finding_text(reasons) == "2 lines pushed the score up and 1 line pulled it down."


def test_highlighted_posting_marks_risk_lowering_sentence_in_words():
    fields = {"description": "We are a registered company. Send your bank details today."}
    reasons = [
        {"field": "description", "sentence": "We are a registered company.", "risk_drop": -0.05}
    ]
    page = highlighted_posting(fields, reasons)
    assert 'class="jg-down" title="lowers the risk by 0.050"' in page


def test_verdict_html_shows_zone_score_and_track_record():
    result = {"zone": "high_risk", "score": 0.91, "thresholds": {"low": 0.12, "high": 0.44}}
    card = verdict_html(result, {"high_risk": {"postings": 68, "fakes": 51}})
    assert "High risk" in card and "0.91" in card and "jg-high_risk" in card
    assert "not a verdict" in card  # the limit is on every result, not only in the docs
    assert "68 test postings" in card and "51 were fake" in card


def test_score_map_matches_the_test_report():
    reports = config.PROJECT_ROOT / "reports"
    scores = json.loads((reports / "score_map.json").read_text(encoding="utf-8"))
    report = json.loads((reports / "test_results.json").read_text(encoding="utf-8"))
    high = report["thresholds_from_validation"]["high"]
    assert len(scores["real"]) + len(scores["fake"]) == report["n"]
    assert len(scores["fake"]) == report["n_fake"]
    caught = sum(s >= high for s in scores["fake"])
    wrong = sum(s >= high for s in scores["real"])
    assert caught == report["zones"]["high_risk"]["fakes"]
    assert caught + wrong == report["zones"]["high_risk"]["postings"]
