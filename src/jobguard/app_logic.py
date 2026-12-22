"""App helpers that need no model: input checks and turning a prediction into display parts.

Kept apart from the Streamlit app (webapp/streamlit_app.py) so they can be unit tested
without loading DistilBERT.
"""

from __future__ import annotations

import html
import re

from jobguard import config
from jobguard.data import clean_field
from jobguard.predict import SENTENCE_END
from jobguard.thresholds import HIGH, LOW, UNSURE, zone

MIN_DESCRIPTION_WORDS = 20
MAX_FIELD_CHARS = 20_000
# A posting written in English uses these small words often; text with almost none of them is
# probably another language, which the models were not trained on.
ENGLISH_STOPWORDS = {
    "the", "and", "to", "of", "a", "in", "for", "is", "you", "with", "on", "are", "we",
    "our", "will", "be", "as", "or", "your", "an", "this", "that", "at", "from", "have",
}  # fmt: skip
MIN_STOPWORD_SHARE = 0.08
# A sentence counts as a reason only if removing it changes the risk by at least this much.
MIN_SHOWN_DROP = 0.01

FIELD_LABELS = {
    "title": "Job title",
    "company_profile": "Company profile",
    "requirements": "Requirements",
    "benefits": "Benefits",
    "description": "Description",
}

ZONE_TEXT = {
    HIGH: (
        "High risk",
        "Several signs of a fake posting. Do not send money or personal documents.",
    ),
    UNSURE: ("Not sure", "The models disagree or the signs are weak. Check the company yourself."),
    LOW: ("Low risk", "Few signs of a fake posting. This is not a guarantee."),
}

_WORD = re.compile(r"[A-Za-zÀ-ÿ']+")


def validate(fields: dict[str, object]) -> list[str]:
    """Problems that stop the prediction. Empty list = input is fine."""
    errors = []
    description = clean_field(fields.get("description"))
    words = _WORD.findall(description)
    if not description:
        errors.append("Please paste the job description. It is the only required field.")
    elif len(words) < MIN_DESCRIPTION_WORDS:
        errors.append(
            f"The description is too short ({len(words)} words). Paste at least "
            f"{MIN_DESCRIPTION_WORDS} words so the models have something to read."
        )
    for name in config.TEXT_FIELDS:
        if len(clean_field(fields.get(name))) > MAX_FIELD_CHARS:
            errors.append(f"{FIELD_LABELS[name]} is longer than {MAX_FIELD_CHARS:,} characters.")
    all_words = [
        w.lower()
        for name in config.TEXT_FIELDS
        for w in _WORD.findall(clean_field(fields.get(name)))
    ]
    if len(words) >= MIN_DESCRIPTION_WORDS:
        share = sum(w in ENGLISH_STOPWORDS for w in all_words) / max(1, len(all_words))
        if share < MIN_STOPWORD_SHARE:
            errors.append(
                "The text does not look like English. The models were trained on English "
                "postings only, so the score would not mean much."
            )
    return errors


def notices(fields: dict[str, object], n_tokens: int, max_tokens: int) -> list[str]:
    """Things the user should know, but that do not stop the prediction."""
    notes = []
    empty = [FIELD_LABELS[n] for n in config.TEXT_FIELDS if not clean_field(fields.get(n))]
    if empty:
        notes.append(
            "Empty fields: " + ", ".join(empty) + ". Fake postings often leave these out, "
            "so an empty field can raise the risk."
        )
    if n_tokens > max_tokens:
        notes.append(
            f"The posting is long ({n_tokens} tokens). DistilBERT reads the first {max_tokens}; "
            "the end of the description is only seen by the TF-IDF model."
        )
    if clean_field(fields.get("company_profile")):
        notes.append(
            "Known limit: fake postings with a well-written company profile are the hardest "
            "case for this model (validation PR-AUC 0.17 on those, 0.90 when it is empty)."
        )
    return notes


def verdict_html(result: dict, zones: dict | None = None) -> str:
    """Result block: the score as the lead figure, the zone, advice and the zone's track record.

    `zones` is the "zones" part of reports/test_results.json: how many test postings fell in
    each zone and how many of them were fake.
    """
    title, advice = ZONE_TEXT[result["zone"]]
    low, high = result["thresholds"]["low"], result["thresholds"]["high"]
    record = ""
    if zones:
        zone_counts = zones[result["zone"]]
        record = (
            f'<p class="jg-record">Of the {zone_counts["postings"]:,} test postings that landed '
            f"in this zone, <b>{zone_counts['fakes']} were fake</b>.</p>"
        )
    return (
        f'<section class="jg-verdict jg-{result["zone"]}" id="jg-result" aria-label="Result">'
        f'<div class="jg-score"><span class="jg-score-value">{result["score"]:.2f}</span>'
        '<span class="jg-score-label">risk score, 0 to 1</span></div>'
        f'<div class="jg-says"><h2 class="jg-zone">{title}</h2>'
        f'<p class="jg-advice">{advice}</p>{record}</div>'
        f'<p class="jg-small">Low risk is below {low:.2f}, high risk from {high:.2f}. The score '
        "is an estimate to help you check, not a verdict.</p></section>"
    )


def zone_badge_html(score: float, low: float, high: float) -> str:
    """Score and zone in the zone's colour, for lists of postings."""
    name = zone(score, low, high)
    return (
        f'<div class="jg-badge jg-{name}"><span class="jg-badge-score">{score:.2f}</span>'
        f'<span class="jg-badge-zone">{ZONE_TEXT[name][0]}</span></div>'
    )


def _signed(value: float) -> str:
    """+0.021, −0.015 (a real minus sign) or 0.000."""
    if abs(value) < 0.0005:
        return "0.000"
    return f"{'+' if value > 0 else '−'}{abs(value):.3f}"


def highlighted_posting(fields: dict[str, object], reasons: list[dict]) -> str:
    """The posting line by line, with the explanation's sentences marked and measured.

    A sentence whose removal lowers the risk is marked "jg-up" (it raised the risk), the
    opposite "jg-down"; small effects stay unmarked but keep their figure in the margin.
    Each row carries --w (mark thickness, by effect size) and --i (drawing order) for the CSS.
    All user text is HTML-escaped.
    """
    drop = {(r["field"], r["sentence"]): r["risk_drop"] for r in reasons}
    blocks = []
    marked = 0
    for name in config.TEXT_FIELDS:
        text = clean_field(fields.get(name))
        label = f'<h4 class="jg-label">{FIELD_LABELS[name]}</h4>'
        if not text:
            blocks.append(
                f'<div class="jg-field jg-field-empty">{label}'
                "<p>Left empty in this posting</p></div>"
            )
            continue
        rows = []
        # Same split as the explanation, but short pieces are kept so nothing disappears.
        for sentence in SENTENCE_END.split(text):
            sentence = sentence.strip()
            if not sentence:
                continue
            value = drop.get((name, sentence))
            line, style = html.escape(sentence), ""
            if value is not None and abs(value) >= MIN_SHOWN_DROP:
                kind, verb = ("jg-up", "raises") if value > 0 else ("jg-down", "lowers")
                tip = f"{verb} the risk by {abs(value):.3f}"
                line = f'<mark class="{kind}" title="{tip}">{line}</mark>'
                width = min(3 + abs(value) * 40, 8)
                style = f' style="--w:{width:.1f}px;--i:{marked}"'
                marked += 1
            figure = "" if value is None else _signed(value)
            rows.append(
                f'<div class="jg-line"{style}><p>{line}</p>'
                f'<span class="jg-figure">{figure}</span></div>'
            )
        blocks.append(f'<div class="jg-field jg-field-{name}">{label}{"".join(rows)}</div>')
    return "".join(blocks)


def finding_text(reasons: list[dict]) -> str:
    """One sentence that sums up the marks on the posting."""
    up = sum(r["risk_drop"] >= MIN_SHOWN_DROP for r in reasons)
    down = sum(r["risk_drop"] <= -MIN_SHOWN_DROP for r in reasons)
    if not up and not down:
        return "No single line moved the score much. It comes from the posting as a whole."
    parts = []
    if up:
        parts.append(f"{up} {'line' if up == 1 else 'lines'} pushed the score up")
    if down:
        parts.append(f"{down} {'line' if down == 1 else 'lines'} pulled it down")
    return " and ".join(parts) + "."
