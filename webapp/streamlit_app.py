"""JobGuard web app (Streamlit).

Tab 1 checks one job posting: fraud risk, zone and the sentences that raised the risk.
Tab 2 matches an uploaded CV to held-out postings and shows the fraud risk of each match.
Tab 3 explains the method and the measured results.

Run locally (from the repo root, so .streamlit/config.toml is read):
    uv run streamlit run webapp/streamlit_app.py
On Streamlit Community Cloud this file is the entrypoint and webapp/requirements.txt lists the
packages. Models are read from ./models when it exists (local training output), otherwise
downloaded once from the Hugging Face Hub repo in JOBGUARD_MODEL_REPO.
"""

from __future__ import annotations

import html
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # lets the cloud app import jobguard without installing it

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
import torch  # noqa: E402

from jobguard import config  # noqa: E402
from jobguard.app_logic import (  # noqa: E402
    FIELD_LABELS,
    highlighted_posting,
    notices,
    reasons_html,
    validate,
    verdict_html,
    zone_badge_html,
)
from jobguard.cv_match import MIN_CV_WORDS, Embedder, read_cv, top_matches  # noqa: E402
from jobguard.data import build_text  # noqa: E402
from jobguard.predict import Predictor  # noqa: E402
from jobguard.transformer import MAX_LEN  # noqa: E402

MODEL_REPO = os.environ.get("JOBGUARD_MODEL_REPO", "1Mood/jobguard-models")
# Pinned Hub commit: models and thresholds.json always come from the same upload, the one
# behind the numbers in the README. Change it only after uploading new models on purpose.
MODEL_REVISION = os.environ.get(
    "JOBGUARD_MODEL_REVISION", "4c8e02ed1ee5f83eeff223e56e7c6d210579c1a6"
)
EXAMPLES = json.loads((Path(__file__).parent / "examples.json").read_text(encoding="utf-8"))
GITHUB = "https://github.com/BerkeArdaTurk21/jobguard"
# Headline numbers come from the committed reports, so the app and the README cannot drift apart.
BOOTSTRAP = json.loads((ROOT / "reports" / "bootstrap_ci.json").read_text(encoding="utf-8"))
TEST_RESULTS = json.loads((ROOT / "reports" / "test_results.json").read_text(encoding="utf-8"))
TEST_PR_AUC = BOOTSTRAP["test"]["average"]["pr_auc"]
TEST_CI_LOW, TEST_CI_HIGH = BOOTSTRAP["test"]["average"]["ci95"]
RANDOM_PR_AUC = TEST_RESULTS["n_fake"] / TEST_RESULTS["n"]  # share of fakes in the test set
N_POSTINGS = 15_654  # EMSCAD after cleaning and de-duplication (data/processed/split_report.json)
N_POOL = 4_689  # CV matching pool: validation and test postings (deploy/model_card.md)
MATCHES_SHOWN = 5
MATCH_CANDIDATES = 50

# Shield mark in the brand blue, drawn for JobGuard (no emoji, no icon font).
MARK_SVG = (
    '<svg class="jg-mark" viewBox="0 0 24 24" width="28" height="28" aria-hidden="true">'
    '<path d="M12 2.5 4.5 5.4v5.9c0 4.6 3.1 8.6 7.5 10.2 4.4-1.6 7.5-5.6 7.5-10.2V5.4L12 2.5Z" '
    'fill="none" stroke="#5B8DEF" stroke-width="1.8" stroke-linejoin="round"/>'
    '<path d="m8.6 12.1 2.4 2.4 4.6-4.8" fill="none" stroke="#5B8DEF" stroke-width="1.8" '
    'stroke-linecap="round" stroke-linejoin="round"/></svg>'
)

# Style: true-black flat (taste-skill app style). Elevation by lightness steps alone,
# colour only on status and data. Grid: one centred column of at most 1180px; the KPI strip is
# four equal cells (4 x 295 = 1180) split by 1px of ground, two cells on a phone.
CSS = """
<style>
:root {
  --jg-ground: #0E1117; --jg-surface: #161A21; --jg-raised: #20242C; --jg-line: #2A2F38;
  --jg-text: #E6E8EE; --jg-muted: #B4B8C2; --jg-faint: #9499A3; --jg-accent: #5B8DEF;
  --jg-high: #FF8587; --jg-high-bg: #2A1619; --jg-mid: #F5B94A; --jg-mid-bg: #2A2113;
  --jg-low: #4CC38A; --jg-low-bg: #132820;
}
.block-container {max-width: 1180px;}
[data-testid="stDecoration"], footer {display: none;}
[data-testid="stHeaderActionElements"] {display: none;}
.jg-num, .jg-kpi-value, .jg-score-value, .jg-tick, .jg-badge {font-variant-numeric: tabular-nums;}

/* Title row */
.jg-head {display: flex; justify-content: space-between; align-items: center; gap: 16px;
  flex-wrap: wrap; margin-bottom: 4px;}
.jg-brand {display: flex; align-items: center; gap: 10px;}
.jg-mark {flex: none; display: block;}
h1.jg-name {font-size: 24px; font-weight: 600; letter-spacing: 0; line-height: 1.2; margin: 0;
  padding: 0;}
.jg-links {display: flex; gap: 20px; font-size: 14px;}
.jg-links a {color: var(--jg-muted) !important; text-decoration: none;}
.jg-links a:hover {color: var(--jg-text) !important; text-decoration: underline;}
.jg-tag {color: var(--jg-muted); font-size: 15px; margin: 6px 0 20px 0; max-width: 760px;}

/* KPI strip: one panel, cells split by 1px of ground */
.jg-kpis {display: grid; grid-template-columns: repeat(4, 1fr); gap: 1px;
  background: var(--jg-ground); border-radius: 8px; overflow: hidden; margin-bottom: 20px;}
.jg-kpi {background: var(--jg-surface); padding: 14px 20px;}
.jg-kpi-label {display: block; font-size: 13px; color: var(--jg-muted);}
.jg-kpi-value {display: block; font-size: 24px; font-weight: 500; line-height: 1.3;
  color: var(--jg-text);}
.jg-kpi-sub {display: block; font-size: 13px; color: var(--jg-faint);}

/* Tabs: the selected tab is marked by brightness, not by the accent */
/* (Streamlit 1.67 draws tabs with react-aria; older versions use data-baseweb) */
[data-testid="stTab"] p, .stTabs [data-baseweb="tab"] p {font-size: 15px; color: var(--jg-muted);}
[data-testid="stTab"][aria-selected="true"] p,
.stTabs [data-baseweb="tab"][aria-selected="true"] p {color: var(--jg-text); font-weight: 500;}
[data-testid="stTab"]:hover p {color: var(--jg-text);}
.stTabs [data-testid="stTab"] .react-aria-SelectionIndicator,
.stTabs [data-baseweb="tab-list"] [data-baseweb="tab-highlight"] {
  background-color: var(--jg-text); border-color: var(--jg-text);}

/* Panels: a lightness step above the ground, no border */
[data-testid="stForm"], .st-key-cv_input {background: var(--jg-surface); border: none;
  border-radius: 8px; padding: 20px;}
.jg-section-title {font-size: 16px; font-weight: 600; color: var(--jg-text);
  margin: 0 0 4px 0;}
.jg-lede {color: var(--jg-muted); font-size: 14px; margin: 0 0 8px 0;}
.jg-empty {border: 1px dashed var(--jg-line); border-radius: 8px; padding: 16px 20px;
  color: var(--jg-muted); font-size: 15px; line-height: 1.55;}

/* Primary action: inverted, light fill with a dark label (about 15:1) */
button[data-testid^="stBaseButton-primary"] {background-color: var(--jg-text);
  border-color: var(--jg-text); color: var(--jg-ground);}
button[data-testid^="stBaseButton-primary"]:hover {background-color: #FFFFFF;
  border-color: #FFFFFF; color: var(--jg-ground);}
button[data-testid^="stBaseButton-primary"] p {color: inherit; font-weight: 600;}

/* Result card */
.jg-card {border-radius: 8px; padding: 18px 20px 14px 20px; margin-bottom: 16px;
  scroll-margin-top: 72px;}
.jg-high_risk {background: var(--jg-high-bg);} .jg-high_risk .jg-zone {color: var(--jg-high);}
.jg-not_sure {background: var(--jg-mid-bg);} .jg-not_sure .jg-zone {color: var(--jg-mid);}
.jg-low_risk {background: var(--jg-low-bg);} .jg-low_risk .jg-zone {color: var(--jg-low);}
.jg-card-head {display: flex; justify-content: space-between; align-items: flex-start;
  gap: 16px;}
.jg-zone {font-size: 20px; font-weight: 600; line-height: 1.3;}
.jg-advice {margin: 4px 0 0 0; font-size: 15px; color: var(--jg-text);}
.jg-score {text-align: right; flex: none;}
.jg-score-value {display: block; font-size: 32px; font-weight: 600; line-height: 1.1;}
.jg-score-label {display: block; font-size: 13px; color: var(--jg-muted);}
.jg-small {font-size: 13px; color: var(--jg-muted); margin: 10px 0 0 0;}

/* Risk scale */
.jg-bar {position: relative; display: flex; height: 10px; border-radius: 5px;
  margin: 18px 0 0 0;}
.jg-seg:first-child {border-radius: 5px 0 0 5px;} .jg-seg:nth-child(3) {border-radius: 0 5px 5px 0;}
.jg-seg-low {background: #30A46C;} .jg-seg-mid {background: #F5A524;}
.jg-seg-high {background: #E5484D;}
.jg-marker {position: absolute; top: -4px; width: 4px; height: 18px; margin-left: -2px;
  background: #FFFFFF; border-radius: 2px; outline: 2px solid var(--jg-ground);}
.jg-ticks {position: relative; height: 18px; margin-top: 4px; font-size: 12px;
  color: var(--jg-muted);}
.jg-tick {position: absolute; top: 0; transform: translateX(-50%);}
.jg-tick:first-child {transform: none;} .jg-tick:last-child {transform: translateX(-100%);}

/* Reasons */
.jg-reasons {margin: 4px 0 12px 0;}
.jg-reason-list {margin: 8px 0 0 0; padding-left: 1.4em;}
.jg-reason-list li {margin: 0 0 10px 0; line-height: 1.5;}
.jg-reason-text {display: block; color: var(--jg-text);}
.jg-reason-meta {display: block; font-size: 13px; color: var(--jg-faint);}
.jg-reasons-none {color: var(--jg-muted);}

/* Highlighted posting: colour plus an underline style, so it does not rely on colour alone */
.jg-legend {font-size: 13px; color: var(--jg-muted); margin: 0 0 12px 0; line-height: 1.8;}
.jg-field {margin-bottom: 12px;}
.jg-label {font-size: 13px; font-weight: 600; color: var(--jg-muted);}
.jg-field p {margin: 2px 0 0 0; line-height: 1.6;}
mark.jg-up {background: rgba(229, 72, 77, 0.28); color: inherit; padding: 1px 2px;
  border-radius: 3px; text-decoration: underline wavy #FF8587; text-underline-offset: 4px;
  text-decoration-thickness: 1px;}
mark.jg-down {background: rgba(48, 164, 108, 0.26); color: inherit; padding: 1px 2px;
  border-radius: 3px; text-decoration: underline dotted #4CC38A; text-underline-offset: 4px;
  text-decoration-thickness: 2px;}

/* CV matches */
.jg-badge {display: inline-block; flex: none; white-space: nowrap; padding: 2px 10px;
  border-radius: 999px; font-size: 13px; font-weight: 500;}
.jg-badge.jg-high_risk {color: var(--jg-high);} .jg-badge.jg-not_sure {color: var(--jg-mid);}
.jg-badge.jg-low_risk {color: var(--jg-low);}
.jg-match {background: var(--jg-surface); border-radius: 8px; padding: 14px 20px;
  margin-bottom: 8px;}
.jg-match-head {display: flex; justify-content: space-between; gap: 12px; align-items: baseline;}
.jg-match-title {font-weight: 600; font-size: 16px;}
.jg-meta {font-size: 13px; color: var(--jg-faint); margin: 2px 0 8px 0;}
.jg-sim {display: flex; align-items: center; gap: 10px; font-size: 13px; color: var(--jg-muted);
  margin-bottom: 8px;}
.jg-sim-track {flex: 1; height: 3px; background: var(--jg-raised); border-radius: 2px;
  max-width: 220px;}
.jg-sim-fill {height: 3px; background: var(--jg-accent); border-radius: 2px;}
.jg-snippet {font-size: 14px; color: var(--jg-muted); line-height: 1.5;}
.jg-count {font-size: 13px; color: var(--jg-faint); margin: 0 0 8px 0;
  scroll-margin-top: 72px;}


@media (max-width: 900px) {
  .block-container {padding-left: 24px; padding-right: 24px;}
}
@media (max-width: 640px) {
  .block-container {padding-left: 20px; padding-right: 20px;}
  /* Phone: keep the two figures that matter for trust and privacy, so the form starts higher */
  .jg-kpis {grid-template-columns: repeat(2, 1fr);}
  .jg-kpi:nth-child(2), .jg-kpi:nth-child(3) {display: none;}
  .jg-kpi {padding: 12px 16px;}
  .jg-kpi-value {font-size: 20px;}
  .jg-tag {margin-bottom: 14px;}
  [data-testid="stForm"], .st-key-cv_input {padding: 16px;}
  .jg-score-value {font-size: 28px;}
}
</style>
"""

SCROLL_TEMPLATE = """
<script>
setTimeout(function () {
  var card = document.getElementById("TARGET_ID");
  if (card && window.innerWidth < 760) {
    var still = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    card.scrollIntoView({behavior: still ? "auto" : "smooth", block: "start"});
  }
}, 150);
</script>
"""
SCROLL_TO_RESULT = SCROLL_TEMPLATE.replace("TARGET_ID", "jg-result")
SCROLL_TO_MATCHES = SCROLL_TEMPLATE.replace("TARGET_ID", "jg-matches")


@st.cache_resource(show_spinner="Loading the models (the first start takes about a minute)...")
def models_dir() -> Path:
    local = ROOT / "models"
    if (local / "distilbert").exists() and (local / "cv_index").exists():
        return local
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(MODEL_REPO, revision=MODEL_REVISION))


@st.cache_resource(show_spinner="Loading the models (the first start takes about a minute)...")
def load_predictor() -> Predictor:
    torch.set_num_threads(2)
    return Predictor(models_dir())


@st.cache_resource(show_spinner="Loading the CV matching model...")
def load_matcher() -> tuple[Embedder, pd.DataFrame, np.ndarray]:
    index = models_dir() / "cv_index"
    return (
        Embedder(),
        pd.read_parquet(index / "postings.parquet"),
        np.load(index / "embeddings.npy"),
    )


def fill_example(index: int) -> None:
    for name in config.TEXT_FIELDS:
        st.session_state[name] = EXAMPLES[index]["fields"][name]
    st.session_state.pop("posting_result", None)  # the old result belongs to other text


def section_head(title: str, lede: str = "") -> None:
    lede_html = f'<p class="jg-lede">{lede}</p>' if lede else ""
    st.markdown(f'<div class="jg-section-title">{title}</div>{lede_html}', unsafe_allow_html=True)


def score_posting(predictor: Predictor) -> None:
    """Runs on submit; keeps the outcome in session state so later reruns still show it."""
    fields = {name: st.session_state.get(name, "") for name in config.TEXT_FIELDS}
    errors = validate(fields)
    if errors:
        st.session_state["posting_result"] = {"errors": errors}
        return
    with st.spinner("Scoring the posting and each of its sentences..."):
        result = predictor.predict(fields)
    n_tokens = len(predictor.tokenizer(build_text(fields))["input_ids"])
    st.session_state["posting_result"] = {
        "errors": [],
        "fields": fields,
        "result": result,
        "notes": notices(fields, n_tokens, MAX_LEN),
    }


def posting_tab(predictor: Predictor) -> None:
    left, right = st.columns([1, 1], gap="large")
    with left:
        section_head(
            "Posting", "Paste the parts you have, or try an example from the validation set."
        )
        # A wrapping row, so the two examples stay side by side on a phone too.
        with st.container(horizontal=True, gap="small", key="examples"):
            for i, example in enumerate(EXAMPLES):
                st.button(
                    f"Example: {example['label']} posting",
                    on_click=fill_example,
                    args=(i,),
                    width="content",
                )
        with st.form("posting", border=False):
            st.text_input(FIELD_LABELS["title"], key="title")
            st.text_area(
                FIELD_LABELS["company_profile"] + " (optional)", key="company_profile", height=90
            )
            st.text_area(
                FIELD_LABELS["requirements"] + " (optional)", key="requirements", height=90
            )
            st.text_area(FIELD_LABELS["benefits"] + " (optional)", key="benefits", height=70)
            st.text_area(FIELD_LABELS["description"] + " (required)", key="description", height=140)
            submitted = st.form_submit_button("Check posting", type="primary", width="stretch")
    with right:
        section_head("Result")
        if submitted:
            score_posting(predictor)
        state = st.session_state.get("posting_result")
        if state is None:
            st.markdown(
                '<div class="jg-empty">Paste a posting into the form and press <b>Check '
                "posting</b>. You get a risk zone, the sentences that raised the risk, and notes "
                "on missing fields.</div>",
                unsafe_allow_html=True,
            )
            return
        if state["errors"]:
            st.warning("**Cannot check this yet.**\n\n" + "\n\n".join(state["errors"]))
            return
        result, fields = state["result"], state["fields"]
        st.markdown(verdict_html(result), unsafe_allow_html=True)
        if submitted:  # on a phone the card is below the form: bring it into view once
            st.html(SCROLL_TO_RESULT, unsafe_allow_javascript=True)
        st.markdown(reasons_html(result["reasons"]), unsafe_allow_html=True)
        for note in state["notes"]:
            if note.startswith("Known limit"):
                st.warning(note)
            else:
                st.info(note)
        with st.expander("Posting with highlighted sentences", expanded=True):
            st.markdown(
                '<p class="jg-legend"><mark class="jg-up">Red, wavy underline</mark>: this '
                'sentence pushes the risk up. <mark class="jg-down">Green, dotted '
                "underline</mark>: it pushes the risk down.</p>",
                unsafe_allow_html=True,
            )
            st.markdown(highlighted_posting(fields, result["reasons"]), unsafe_allow_html=True)


def find_matches(upload, pasted: str) -> None:
    """Runs on the button; keeps the candidates in session state so the filter can change."""
    st.session_state.pop("cv_matches", None)
    st.session_state.pop("cv_error", None)
    try:
        text = read_cv(upload.name, upload.getvalue()) if upload else pasted.strip()
    except ValueError as error:
        st.session_state["cv_error"] = str(error)
        return
    except Exception:  # damaged or encrypted files
        st.session_state["cv_error"] = (
            "This file could not be read. Try another format or paste the text."
        )
        return
    if len(text.split()) < MIN_CV_WORDS:
        st.session_state["cv_error"] = (
            f"The CV text is too short ({len(text.split())} words, at least {MIN_CV_WORDS}). "
            "A scanned PDF has no text layer; paste the text instead."
        )
        return
    embedder, _, matrix = load_matcher()
    order, similarities = top_matches(embedder.encode_document(text), matrix, k=MATCH_CANDIDATES)
    # Only row numbers and scores are kept, never the CV text.
    st.session_state["cv_matches"] = [
        (int(i), float(s)) for i, s in zip(order, similarities, strict=True)
    ]


def match_html(row: pd.Series, similarity: float, low: float, high: float) -> str:
    meta = " · ".join(
        part for part in (row["location"], row["employment_type"], row["industry"]) if part
    )
    # The pool stores the dataset's own label as "fake" or "real": a fact, not a prediction.
    label = f"labelled {html.escape(str(row['label']))} in the dataset"
    width = min(max(similarity, 0.0), 1.0) * 100
    return (
        '<div class="jg-match"><div class="jg-match-head">'
        f'<span class="jg-match-title">{html.escape(str(row["title"]))}</span>'
        f"{zone_badge_html(float(row['score']), low, high)}</div>"
        f'<div class="jg-meta">{html.escape(meta) or "—"} · {label}</div>'
        f'<div class="jg-sim"><span>similarity <span class="jg-num">{similarity:.2f}</span>'
        f'</span><span class="jg-sim-track"><span class="jg-sim-fill" style="display:block;'
        f'width:{width:.0f}%"></span></span></div>'
        f'<div class="jg-snippet">{html.escape(str(row["snippet"]))}…</div></div>'
    )


def cv_tab(low: float, high: float) -> None:
    left, right = st.columns([1, 1], gap="large")
    with left:
        section_head(
            "Your CV",
            f"JobGuard finds the {MATCHES_SHOWN} most similar postings in its held-out pool "
            f"({N_POOL:,} EMSCAD postings not used for training), each with its fraud risk.",
        )
        with st.container(key="cv_input"):
            st.caption("Your CV is read in memory only. It is not saved, logged or sent anywhere.")
            upload = st.file_uploader(
                "CV file (PDF, DOCX or TXT, max 5 MB)", type=["pdf", "docx", "txt"]
            )
            pasted = st.text_area("…or paste the CV text", height=120)
            pressed = st.button("Find matching postings", type="primary", width="stretch")
            if pressed:
                find_matches(upload, pasted)
    with right:
        section_head("Matching postings")
        if "cv_error" in st.session_state:
            st.warning(st.session_state["cv_error"])
            return
        candidates = st.session_state.get("cv_matches")
        if candidates is None:
            st.markdown(
                '<div class="jg-empty">Upload or paste a CV, then press <b>Find matching '
                "postings</b>. The closest postings appear here with their risk zone.</div>",
                unsafe_allow_html=True,
            )
            return
        hide_risky = st.toggle("Hide high-risk postings", key="hide_high_risk")
        _, postings, _ = load_matcher()
        shown, hidden = [], 0
        for i, similarity in candidates:
            row = postings.iloc[i]
            if hide_risky and row["score"] >= high:
                hidden += 1
                continue
            shown.append((row, similarity))
            if len(shown) == MATCHES_SHOWN:
                break
        if not shown:
            st.info(
                f"All {len(candidates)} closest postings are high risk. "
                "Turn the filter off to see them."
            )
            return
        count = f"Top {len(shown)} of {N_POOL:,} postings by similarity"
        if hidden:
            count += f", {hidden} high-risk {'posting' if hidden == 1 else 'postings'} hidden"
        st.markdown(f'<p class="jg-count" id="jg-matches">{count}.</p>', unsafe_allow_html=True)
        st.markdown(
            "".join(match_html(row, sim, low, high) for row, sim in shown),
            unsafe_allow_html=True,
        )
        if pressed:  # on a phone the list is below the form: bring it into view once
            st.html(SCROLL_TO_MATCHES, unsafe_allow_javascript=True)


def about_tab() -> None:
    method, results = st.columns([1, 1], gap="large")
    with method:
        st.markdown(
            """
### How a posting is scored

1. The fields are joined in a fixed order with markers (`[TITLE] … [DESCRIPTION]`); empty
   fields become `[EMPTY]`, links, e-mails and phone numbers become `[URL]`, `[EMAIL]`,
   `[PHONE]`.
2. Two models give a probability of "fake": **TF-IDF + logistic regression** and a fine-tuned
   **DistilBERT** (first 512 tokens). The app uses their average.
3. Two thresholds chosen on validation data split the score into **low risk**, **not sure** and
   **high risk**.
4. **Explanation:** each sentence is removed in turn and the posting is scored again; the
   sentences whose removal lowers the risk most are the reasons.

### CV matching

The CV is embedded with all-MiniLM-L6-v2 and the postings are ranked by cosine similarity.
"""
        )
    with results:
        st.markdown(
            f"""
### Measured results

EMSCAD, split by company and near-duplicates so no posting has a copy in training.

| | Validation | Test (evaluated once) |
|---|---:|---:|
| PR-AUC, TF-IDF + LR | 0.676 | 0.595 |
| PR-AUC, DistilBERT | 0.713 | 0.604 |
| PR-AUC, average (app) | 0.744 | 0.630 |
| Fakes above the low-risk threshold | 85% | 84.6% |
| Precision in the high-risk zone | 0.80 | 0.75 |

### Limits

Fake postings with a well-written company profile are the hardest case. The data is from
2012-2014 and in English. The score is an estimate for a person to check, not a verdict.

Data: Employment Scam Aegean Dataset (EMSCAD), University of the Aegean, CC0.
[Code]({GITHUB}) · [Models](https://huggingface.co/{MODEL_REPO})
"""
        )


st.set_page_config(
    page_title="JobGuard · fake job posting check", page_icon=":material/shield:", layout="wide"
)
st.markdown(CSS, unsafe_allow_html=True)
st.markdown(
    '<header class="jg-head"><div class="jg-brand">'
    f'{MARK_SVG}<h1 class="jg-name">JobGuard</h1></div>'
    f'<nav class="jg-links" aria-label="Project links"><a href="{GITHUB}" target="_blank" '
    f'rel="noopener">Code</a><a href="https://huggingface.co/{MODEL_REPO}" target="_blank" '
    'rel="noopener">Models</a></nav></header>'
    '<p class="jg-tag">Check a job posting for signs of fraud, see which sentences raised the '
    "risk, and match your CV to postings with their fraud risk.</p>"
    '<div class="jg-kpis">'
    '<div class="jg-kpi"><span class="jg-kpi-label">Test PR-AUC</span>'
    f'<span class="jg-kpi-value">{TEST_PR_AUC:.2f}</span>'
    f'<span class="jg-kpi-sub">95% CI {TEST_CI_LOW:.2f}–{TEST_CI_HIGH:.2f} · random '
    f"{RANDOM_PR_AUC:.2f}</span></div>"
    '<div class="jg-kpi"><span class="jg-kpi-label">Postings</span>'
    f'<span class="jg-kpi-value">{N_POSTINGS:,}</span>'
    '<span class="jg-kpi-sub">EMSCAD, after cleaning</span></div>'
    '<div class="jg-kpi"><span class="jg-kpi-label">Models</span>'
    '<span class="jg-kpi-value">2</span>'
    '<span class="jg-kpi-sub">DistilBERT + TF-IDF, averaged</span></div>'
    '<div class="jg-kpi"><span class="jg-kpi-label">Stored</span>'
    '<span class="jg-kpi-value">0</span>'
    '<span class="jg-kpi-sub">postings and CVs stay in memory</span></div>'
    "</div>",
    unsafe_allow_html=True,
)

check, match, about = st.tabs(["Check a posting", "Match my CV", "How it works"])
with check:
    # Loaded inside the first tab so the header and tabs are drawn before the models load.
    predictor = load_predictor()
    posting_tab(predictor)
with match:
    cv_tab(predictor.thresholds["low"], predictor.thresholds["high"])
with about:
    about_tab()
st.caption(f"A Deep Learning course project at Vizja University · [GitHub]({GITHUB})")
