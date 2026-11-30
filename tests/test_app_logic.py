"""Tests for the app's input checks and display helpers (no model needed)."""

from jobguard.app_logic import (
    MAX_FIELD_CHARS,
    highlighted_posting,
    notices,
    reasons_markdown,
    risk_bar_html,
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
    assert '<mark class="jg-up" title="risk drop +0.200">Earn money from home today.</mark>' in page
    assert "Driver" in page  # shorter than the explanation's minimum, still shown
    assert "Call us now." in page and "Call us now.</mark>" not in page


def test_highlighted_posting_escapes_html():
    page = highlighted_posting({"description": "<script>alert(1)</script> Apply now."}, [])
    assert "<script>" not in page and "&lt;script&gt;" in page


def test_risk_bar_marker_and_zone_widths():
    bar = risk_bar_html(0.5, low=0.1, high=0.4)
    assert "left:50.0%" in bar
    assert "width:10.0%" in bar and "width:30.0%" in bar and "width:60.0%" in bar


def test_zone_badge_uses_zone_name():
    assert "High risk · 0.90" in zone_badge_html(0.9, 0.1, 0.4)
    assert "jg-low_risk" in zone_badge_html(0.05, 0.1, 0.4)


def test_reasons_markdown_without_strong_sentences():
    text = reasons_markdown([{"field": "title", "sentence": "Clerk job", "risk_drop": 0.001}])
    assert "No single sentence" in text


def test_verdict_html_shows_zone_and_score():
    result = {"zone": "high_risk", "score": 0.91, "thresholds": {"low": 0.12, "high": 0.44}}
    card = verdict_html(result)
    assert "High risk" in card and "0.91" in card and "jg-high_risk" in card
