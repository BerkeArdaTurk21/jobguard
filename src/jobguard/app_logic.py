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


def verdict_html(result: dict) -> str:
    """Result card: zone, advice, the score as the lead figure and the risk scale under it."""
    title, advice = ZONE_TEXT[result["zone"]]
    score = result["score"]
    low, high = result["thresholds"]["low"], result["thresholds"]["high"]
    return (
        f'<section class="jg-card jg-{result["zone"]}" id="jg-result" aria-label="Result">'
        '<div class="jg-card-head"><div>'
        f'<div class="jg-zone">{title}</div>'
        f'<p class="jg-advice">{advice}</p></div>'
        f'<div class="jg-score"><span class="jg-score-value">{score:.2f}</span>'
        '<span class="jg-score-label">risk score, 0 to 1</span></div></div>'
        f"{risk_bar_html(score, low, high)}"
        f'<p class="jg-small">Low risk below {low:.2f}, high risk from {high:.2f} (thresholds '
        "chosen on validation data). An estimate to help you check, not a verdict.</p>"
        "</section>"
    )


def risk_bar_html(score: float, low: float, high: float) -> str:
    """Horizontal scale from 0 to 1 with the three zones, the two thresholds and the score."""
    position = min(max(score, 0.0), 1.0) * 100
    ticks = "".join(
        f'<span class="jg-tick" style="left:{value * 100:.1f}%">{text}</span>'
        for value, text in ((0.0, "0"), (low, f"{low:.2f}"), (high, f"{high:.2f}"), (1.0, "1"))
    )
    return (
        f'<div class="jg-bar" role="img" aria-label="Risk score {score:.2f} on a scale from 0 '
        f'to 1. Low risk below {low:.2f}, high risk from {high:.2f}.">'
        f'<div class="jg-seg jg-seg-low" style="width:{low * 100:.1f}%"></div>'
        f'<div class="jg-seg jg-seg-mid" style="width:{(high - low) * 100:.1f}%"></div>'
        f'<div class="jg-seg jg-seg-high" style="width:{(1 - high) * 100:.1f}%"></div>'
        f'<div class="jg-marker" style="left:{position:.1f}%"></div>'
        "</div>"
        f'<div class="jg-ticks" aria-hidden="true">{ticks}</div>'
    )


def zone_badge_html(score: float, low: float, high: float) -> str:
    """Small coloured label with the zone and score, for lists of postings."""
    name = zone(score, low, high)
    return f'<span class="jg-badge jg-{name}">{ZONE_TEXT[name][0]} · {score:.2f}</span>'


def highlighted_posting(fields: dict[str, object], reasons: list[dict]) -> str:
    """The posting as HTML, field by field, with the explanation's sentences marked.

    A sentence whose removal lowers the risk is marked red ("raises risk"), the opposite
    green ("lowers risk"); small effects stay unmarked. All user text is HTML-escaped.
    """
    drop = {(r["field"], r["sentence"]): r["risk_drop"] for r in reasons}
    blocks = []
    for name in config.TEXT_FIELDS:
        text = clean_field(fields.get(name))
        if not text:
            continue
        parts = []
        # Same split as the explanation, but short pieces are kept so nothing disappears.
        for sentence in SENTENCE_END.split(text):
            sentence = sentence.strip()
            if not sentence:
                continue
            value = drop.get((name, sentence), 0.0)
            safe = html.escape(sentence)
            if value >= MIN_SHOWN_DROP:
                tip = f"raises the risk by {value:.3f}"
                parts.append(f'<mark class="jg-up" title="{tip}">{safe}</mark>')
            elif value <= -MIN_SHOWN_DROP:
                tip = f"lowers the risk by {-value:.3f}"
                parts.append(f'<mark class="jg-down" title="{tip}">{safe}</mark>')
            else:
                parts.append(safe)
        blocks.append(
            f'<div class="jg-field"><div class="jg-label">{FIELD_LABELS[name]}</div>'
            f"<p>{' '.join(parts)}</p></div>"
        )
    return "".join(blocks)


def reasons_html(reasons: list[dict], top: int = 5) -> str:
    """Top sentences that raised the risk, as an HTML list. All user text is HTML-escaped."""
    shown = [r for r in reasons if r["risk_drop"] >= MIN_SHOWN_DROP][:top]
    if not shown:
        return (
            '<p class="jg-reasons-none">No single sentence changed the risk much. The score '
            "comes from the posting as a whole.</p>"
        )
    items = []
    for r in shown:
        sentence = r["sentence"] if len(r["sentence"]) <= 160 else r["sentence"][:157] + "..."
        items.append(
            f'<li><span class="jg-reason-text">{html.escape(sentence)}</span>'
            f'<span class="jg-reason-meta">{FIELD_LABELS[r["field"]]} · raises the risk by '
            f'<span class="jg-num">{r["risk_drop"]:.3f}</span></span></li>'
        )
    return (
        '<div class="jg-reasons"><div class="jg-section-title">Sentences that raised the risk '
        'most</div><p class="jg-small">How much lower the score gets when the sentence is '
        f'removed.</p><ol class="jg-reason-list">{"".join(items)}</ol></div>'
    )
