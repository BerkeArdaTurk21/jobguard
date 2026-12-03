"""JobGuard web app (Streamlit).

Tab 1 checks one job posting: fraud risk, zone and the sentences that raised the risk.
Tab 2 matches an uploaded CV to held-out postings and shows the fraud risk of each match.
Tab 3 explains the method and the measured results.

Run locally:  uv run streamlit run webapp/streamlit_app.py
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
    reasons_markdown,
    risk_bar_html,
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

CSS = """
<style>
.block-container {max-width: 1180px; padding-top: 3.5rem;}
.jg-hero {display: flex; align-items: center; gap: 14px; margin-bottom: 4px;}
.jg-logo {width: 44px; height: 44px; border-radius: 12px; display: grid; place-items: center;
  background: linear-gradient(135deg, #5B8DEF, #3B5BDB); font-size: 24px;}
.jg-name {font-size: 2rem; font-weight: 750; letter-spacing: -0.02em; line-height: 1;}
.jg-tag {opacity: 0.72; margin: 6px 0 18px 0;}
.jg-stats {display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px;
  margin-bottom: 18px;}
.jg-stat {background: #161B26; border: 1px solid #242B3A; border-radius: 10px; padding: 10px 14px;}
.jg-stat b {display: block; font-size: 1.25rem; font-variant-numeric: tabular-nums;}
.jg-stat span {font-size: 0.8rem; opacity: 0.7;}
.jg-card {border-radius: 12px; padding: 16px 20px; border: 1px solid; margin-bottom: 12px;}
.jg-card p {margin: 6px 0 0 0;}
.jg-zone {font-size: 1.5rem; font-weight: 700;}
.jg-score {font-size: 1rem; opacity: 0.85; font-variant-numeric: tabular-nums;}
.jg-small {font-size: 0.82rem; opacity: 0.7;}
.jg-high_risk {border-color: #E5484D; background: rgba(229, 72, 77, 0.10);}
.jg-not_sure {border-color: #F5A524; background: rgba(245, 165, 36, 0.10);}
.jg-low_risk {border-color: #30A46C; background: rgba(48, 164, 108, 0.10);}
.jg-bar {position: relative; display: flex; height: 10px; border-radius: 6px; overflow: hidden;
  margin: 4px 0 4px 0;}
.jg-seg-low {background: #30A46C;} .jg-seg-mid {background: #F5A524;}
.jg-seg-high {background: #E5484D;}
.jg-marker {position: absolute; top: -3px; width: 4px; height: 16px; margin-left: -2px;
  background: #fff; border-radius: 2px; box-shadow: 0 0 0 2px #0E1117;}
.jg-bar-labels {display: flex; justify-content: space-between; font-size: 0.72rem; opacity: 0.6;
  margin-bottom: 14px;}
.jg-field {margin-bottom: 10px;}
.jg-label {font-size: 0.75rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em;
  opacity: 0.6;}
.jg-field p {margin: 2px 0 0 0; line-height: 1.6;}
mark.jg-up {background: rgba(229, 72, 77, 0.30); color: inherit; padding: 1px 2px;
  border-radius: 3px;}
mark.jg-down {background: rgba(48, 164, 108, 0.30); color: inherit; padding: 1px 2px;
  border-radius: 3px;}
.jg-badge {display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: 0.8rem;
  border: 1px solid; font-variant-numeric: tabular-nums;}
.jg-match {background: #161B26; border: 1px solid #242B3A; border-radius: 12px;
  padding: 14px 18px; margin-bottom: 10px;}
.jg-match-head {display: flex; justify-content: space-between; gap: 12px; align-items: baseline;
  flex-wrap: wrap;}
.jg-match-title {font-weight: 650; font-size: 1.05rem;}
.jg-meta {font-size: 0.82rem; opacity: 0.68; margin: 2px 0 6px 0;}
.jg-snippet {font-size: 0.9rem; opacity: 0.85; line-height: 1.5;}
</style>
"""


@st.cache_resource(show_spinner="Loading the models (the first start takes about a minute)...")
def models_dir() -> Path:
    local = ROOT / "models"
    if (local / "distilbert").exists() and (local / "cv_index").exists():
        return local
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(MODEL_REPO, revision=MODEL_REVISION))


@st.cache_resource(show_spinner=False)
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


def posting_tab(predictor: Predictor) -> None:
    left, right = st.columns([1, 1], gap="large")
    with left:
        st.caption("Try an example from the validation set:")
        buttons = st.columns(len(EXAMPLES))
        for i, example in enumerate(EXAMPLES):
            buttons[i].button(
                f"Example: {example['label']} posting",
                on_click=fill_example,
                args=(i,),
                width="stretch",
            )
        with st.form("posting", border=True):
            st.text_input(FIELD_LABELS["title"], key="title")
            st.text_area(
                FIELD_LABELS["company_profile"] + " (optional)", key="company_profile", height=90
            )
            st.text_area(
                FIELD_LABELS["requirements"] + " (optional)", key="requirements", height=90
            )
            st.text_area(FIELD_LABELS["benefits"] + " (optional)", key="benefits", height=70)
            st.text_area(FIELD_LABELS["description"] + " (required)", key="description", height=200)
            submitted = st.form_submit_button("Check posting", type="primary", width="stretch")
    with right:
        if not submitted:
            st.info(
                "Paste a posting into the form and press **Check posting**. You get a risk zone, "
                "the sentences that raised the risk, and notes on missing fields."
            )
            return
        fields = {name: st.session_state.get(name, "") for name in config.TEXT_FIELDS}
        errors = validate(fields)
        if errors:
            st.warning("**Cannot check this yet.**\n\n" + "\n\n".join(errors))
            return
        with st.spinner("Scoring the posting and each of its sentences..."):
            result = predictor.predict(fields)
        n_tokens = len(predictor.tokenizer(build_text(fields))["input_ids"])
        low, high = result["thresholds"]["low"], result["thresholds"]["high"]
        st.markdown(verdict_html(result), unsafe_allow_html=True)
        st.markdown(risk_bar_html(result["score"], low, high), unsafe_allow_html=True)
        st.markdown(reasons_markdown(result["reasons"]))
        for note in notices(fields, n_tokens, MAX_LEN):
            st.caption("ℹ️ " + note)
        with st.expander("Posting with highlighted sentences", expanded=True):
            st.caption("Red: removing the sentence lowers the risk. Green: it raises it.")
            st.markdown(highlighted_posting(fields, result["reasons"]), unsafe_allow_html=True)


def cv_tab(low: float, high: float) -> None:
    st.write(
        "Upload a CV and JobGuard finds the five most similar postings from its held-out pool "
        "(4,689 EMSCAD postings not used for training), each with its fraud risk."
    )
    st.caption("🔒 Your CV is read in memory only. It is not saved, logged or sent anywhere.")
    upload = st.file_uploader("CV file (PDF, DOCX or TXT, max 5 MB)", type=["pdf", "docx", "txt"])
    pasted = st.text_area("…or paste the CV text", height=120)
    hide_risky = st.toggle("Hide high-risk postings", value=False)
    if not st.button("Find matching postings", type="primary"):
        return
    try:
        text = read_cv(upload.name, upload.getvalue()) if upload else pasted.strip()
    except ValueError as error:
        st.warning(str(error))
        return
    except Exception:  # damaged or encrypted files
        st.warning("This file could not be read. Try another format or paste the text.")
        return
    if len(text.split()) < MIN_CV_WORDS:
        st.warning(
            f"The CV text is too short ({len(text.split())} words, at least {MIN_CV_WORDS}). "
            "A scanned PDF has no text layer; paste the text instead."
        )
        return
    embedder, postings, matrix = load_matcher()
    order, similarities = top_matches(embedder.encode_document(text), matrix, k=50)
    shown = 0
    for i, similarity in zip(order, similarities, strict=True):
        row = postings.iloc[int(i)]
        if hide_risky and row["score"] >= high:
            continue
        meta = " · ".join(
            part for part in (row["location"], row["employment_type"], row["industry"]) if part
        )
        st.markdown(
            '<div class="jg-match"><div class="jg-match-head">'
            f'<span class="jg-match-title">{html.escape(row["title"])}</span>'
            f"{zone_badge_html(float(row['score']), low, high)}</div>"
            f'<div class="jg-meta">{html.escape(meta)} · match {similarity:.0%} · '
            f"dataset label: {row['label']}</div>"
            f'<div class="jg-snippet">{html.escape(row["snippet"])}…</div></div>',
            unsafe_allow_html=True,
        )
        shown += 1
        if shown == 5:
            break


def about_tab() -> None:
    st.markdown(
        f"""
**How a posting is scored**

1. The fields are joined in a fixed order with markers (`[TITLE] … [DESCRIPTION]`); empty fields
   become `[EMPTY]`, links, e-mails and phone numbers become `[URL]`, `[EMAIL]`, `[PHONE]`.
2. Two models give a probability of "fake": **TF-IDF + logistic regression** and a fine-tuned
   **DistilBERT** (first 512 tokens). The app uses their average.
3. Two thresholds chosen on validation data split the score into **low risk**, **not sure** and
   **high risk**.
4. **Explanation:** each sentence is removed in turn and the posting is scored again; the
   sentences whose removal lowers the risk most are the reasons.

**CV matching** embeds the CV with all-MiniLM-L6-v2 and ranks postings by cosine similarity.

**Measured results** (EMSCAD, split by company and near-duplicates so no posting has a copy in
training):

| | Validation | Test (evaluated once) |
|---|---|---|
| PR-AUC, TF-IDF + LR | 0.676 | 0.595 |
| PR-AUC, DistilBERT | 0.713 | 0.604 |
| PR-AUC, average (app) | 0.744 | 0.630 |
| Fakes above the low-risk threshold | 85% | 84.6% |
| Precision in the high-risk zone | 0.80 | 0.75 |

**Limits.** Fake postings with a well-written company profile are the hardest case. The data is
from 2012-2014 and in English. The score is an estimate for a person to check, not a verdict.

Data: Employment Scam Aegean Dataset (EMSCAD), University of the Aegean, CC0. ·
[Code]({GITHUB}) · [Models](https://huggingface.co/{MODEL_REPO})
"""
    )


st.set_page_config(page_title="JobGuard · fake job posting check", page_icon="🛡️", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)
st.markdown(
    '<div class="jg-hero"><div class="jg-logo">🛡️</div><div class="jg-name">JobGuard</div></div>'
    '<div class="jg-tag">Check a job posting for signs of fraud, see which sentences raised the '
    "risk, and match your CV to postings with their fraud risk.</div>"
    '<div class="jg-stats">'
    '<div class="jg-stat"><b>0.63</b><span>test PR-AUC (random: 0.04)</span></div>'
    '<div class="jg-stat"><b>15,654</b><span>EMSCAD postings after cleaning</span></div>'
    '<div class="jg-stat"><b>2 models</b><span>DistilBERT + TF-IDF</span></div>'
    '<div class="jg-stat"><b>0 stored</b><span>postings and CVs stay in memory</span></div>'
    "</div>",
    unsafe_allow_html=True,
)

predictor = load_predictor()
check, match, about = st.tabs(["Check a posting", "Match my CV", "How it works"])
with check:
    posting_tab(predictor)
with match:
    cv_tab(predictor.thresholds["low"], predictor.thresholds["high"])
with about:
    about_tab()
st.caption(f"A Deep Learning course project at Vizja University · [GitHub]({GITHUB})")
