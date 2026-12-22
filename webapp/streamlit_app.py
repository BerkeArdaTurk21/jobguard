"""JobGuard web app (Streamlit).

The title row holds the score map: every test posting as a dot, a cut-off line to drag, and the
place of the posting that was just checked (webapp/score_map.js).
Tab 1 checks one job posting: fraud risk, zone and what each sentence did to the score.
Tab 2 matches an uploaded CV to held-out postings and shows the fraud risk of each match.
Tab 3 explains the method and the measured results.

Run locally (from the repo root, so .streamlit/config.toml is read):
    uv run streamlit run webapp/streamlit_app.py
On Streamlit Community Cloud this file is the entrypoint and webapp/requirements.txt lists the
packages. Models are read from ./models when it exists (local training output), otherwise
downloaded once from the Hugging Face Hub repo in JOBGUARD_MODEL_REPO.
"""

from __future__ import annotations

import base64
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
    finding_text,
    highlighted_posting,
    notices,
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
WEBAPP = Path(__file__).parent
MODELS_PAGE = f"https://huggingface.co/{MODEL_REPO}"


def read_report(name: str) -> dict:
    return json.loads((ROOT / "reports" / name).read_text(encoding="utf-8"))


# Every number on the page comes from the committed reports, so the app and the README cannot
# drift apart.
BOOTSTRAP = read_report("bootstrap_ci.json")
TEST_RESULTS = read_report("test_results.json")
SCORE_MAP = read_report("score_map.json")
ZONES = TEST_RESULTS["zones"]
N_TEST, N_FAKE = TEST_RESULTS["n"], TEST_RESULTS["n_fake"]
RANDOM_PR_AUC = N_FAKE / N_TEST  # share of fakes in the test set
N_POOL = 4_689  # CV matching pool: validation and test postings (deploy/model_card.md)
MATCHES_SHOWN = 5
MATCH_CANDIDATES = 50

# The mark: a two-ended checking pencil, red on one end and blue on the other.
# As an <img>, because st.html removes inline SVG.
MARK_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 56 14">'
    '<path d="M0 7 12 1h16v12H12Z" fill="#C8281B"/><path d="M56 7 44 1H28v12h16Z" fill="#1E4CC9"/>'
    '<path d="M12 1v12L4.5 9.2V4.8ZM44 1v12l7.5-3.8V4.8Z" fill="#E9D3AE"/></svg>'
)
MARK = (
    '<img class="jg-mark" width="64" height="16" alt="" '
    f'src="data:image/svg+xml;base64,{base64.b64encode(MARK_SVG.encode()).decode()}">'
)

SCORE_MAP_HTML = f"""
<div class="map">
  <p class="finding">Flag every posting above <b data-cut></b> and you catch
    <b class="caught"><span data-caught></span> fakes</b>, with
    <b><span data-wrong></span> real</b> postings flagged by mistake.</p>
  <div class="plot">
    <canvas aria-hidden="true"></canvas>
    <input type="range" min="0" max="1000" step="1" aria-label="Cut-off score">
    <div class="cut" aria-hidden="true"><span class="grip"></span></div>
    <div class="pin"><span></span></div>
  </div>
  <div class="axis" aria-hidden="true"><span></span><span></span><span></span></div>
  <div class="ticks" aria-hidden="true"></div>
  <div class="zones">
    <span><b>Low risk</b>
      {ZONES["low_risk"]["fakes"]} fakes in {ZONES["low_risk"]["postings"]:,}</span>
    <span><b>Not sure</b>{ZONES["not_sure"]["fakes"]} in {ZONES["not_sure"]["postings"]:,}</span>
    <span><b>High risk</b>{ZONES["high_risk"]["fakes"]} in {ZONES["high_risk"]["postings"]:,}</span>
  </div>
  <p class="note">Each dot is one of {N_TEST:,} postings the models never trained on, placed by its
    risk score. Red dots are the {N_FAKE} fakes, black dots are real postings
    above the line. Drag the line to move the cut-off.</p>
</div>
"""
score_map = st.components.v2.component(
    "jobguard_score_map",
    html=SCORE_MAP_HTML,
    css=(WEBAPP / "score_map.css").read_text(encoding="utf-8"),
    js=(WEBAPP / "score_map.js").read_text(encoding="utf-8"),
)

# Brings a result into view: always when it was started from the title row, otherwise only on a
# phone, where the result is below the form.
SCROLL_TEMPLATE = """
<script>
(function () {
  var fromTitle = FROM_TITLE;
  function show() {
    var target = document.getElementById("TARGET_ID");
    if (target && (fromTitle || window.innerWidth < 760)) {
      var still = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
      target.scrollIntoView({behavior: still ? "auto" : "smooth", block: "start"});
    }
  }
  setTimeout(function () {
    var tab = document.querySelector('[data-testid="stTab"]');
    if (fromTitle && tab && tab.getAttribute("aria-selected") !== "true") {
      tab.click();
      setTimeout(show, 200);  // the panel has to be laid out before it can be scrolled to
    } else {
      show();
    }
  }, fromTitle ? 1200 : 150);
})();
</script>
"""


def scroll_to(target: str, from_title: bool = False) -> None:
    script = SCROLL_TEMPLATE.replace("TARGET_ID", target)
    st.html(
        script.replace("FROM_TITLE", "true" if from_title else "false"),
        unsafe_allow_javascript=True,
    )


SAMPLE_SHEET = """
<div class="jg-sheet">
  <h2 class="jg-h">The marked posting appears here</h2>
  <p class="jg-lede">Every line is taken out once and the posting is scored again. The change is
  written in the margin.</p>
  <div class="jg-sample">
    <div class="jg-line" style="--i:0"><p><mark class="jg-up">Red: this line pushed the score
    up.</mark></p><span class="jg-figure">+</span></div>
    <div class="jg-line" style="--i:1"><p><mark class="jg-down">Blue: this line pulled it
    down.</mark></p><span class="jg-figure">−</span></div>
    <div class="jg-line"><p>No mark: the line made almost no difference.</p>
    <span class="jg-figure">0</span></div>
  </div>
</div>
"""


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


def use_example(index: int) -> None:
    for name in config.TEXT_FIELDS:
        st.session_state[name] = EXAMPLES[index]["fields"][name]
    st.session_state.pop("posting_result", None)  # the old result belongs to other text
    st.session_state["check_now"] = True


def heading(title: str, lede: str = "") -> None:
    lede_html = f'<p class="jg-lede">{lede}</p>' if lede else ""
    st.html(f'<h2 class="jg-h">{title}</h2>{lede_html}')


def score_posting(predictor: Predictor) -> None:
    """Keeps the outcome in session state so later reruns still show it."""
    fields = {name: st.session_state.get(name, "") for name in config.TEXT_FIELDS}
    errors = validate(fields)
    if errors:
        st.session_state["posting_result"] = {"errors": errors}
        return
    with st.spinner("Reading the posting line by line..."):
        result = predictor.predict(fields)
    n_tokens = len(predictor.tokenizer(build_text(fields))["input_ids"])
    st.session_state["posting_result"] = {
        "errors": [],
        "fields": fields,
        "result": result,
        "notes": notices(fields, n_tokens, MAX_LEN),
    }


def posting_tab(predictor: Predictor) -> None:
    left, right = st.columns([5, 7], gap="large")
    with left:
        heading(
            "Paste the posting",
            "Only the description is required, but an empty field can raise the risk.",
        )
        with st.form("posting", border=False):
            st.text_input(FIELD_LABELS["title"], key="title")
            st.text_area(FIELD_LABELS["description"] + " (required)", key="description", height=180)
            st.text_area(
                FIELD_LABELS["company_profile"] + " (optional)", key="company_profile", height=90
            )
            st.text_area(
                FIELD_LABELS["requirements"] + " (optional)", key="requirements", height=90
            )
            st.text_area(FIELD_LABELS["benefits"] + " (optional)", key="benefits", height=90)
            submitted = st.form_submit_button("Check posting", type="primary", width="stretch")
    with right:
        from_title = st.session_state.pop("check_now", False)
        if submitted or from_title:
            score_posting(predictor)
            st.session_state["posting_result"]["from_title"] = from_title
            # Run again from the top: the score map above has to show the new score too.
            st.session_state["show_result"] = True
            st.rerun()
        state = st.session_state.get("posting_result")
        if state is None:
            st.html(SAMPLE_SHEET)
            return
        if state["errors"]:
            st.warning("**Cannot check this yet.**\n\n" + "\n\n".join(state["errors"]))
            return
        result, fields = state["result"], state["fields"]
        late = "jg-late" if state["from_title"] else ""
        st.html(f'<div class="{late}">{verdict_html(result, ZONES)}</div>')
        st.html(
            f'<div class="jg-sheet {late}"><div class="jg-sheet-head">'
            f'<h2 class="jg-h">{finding_text(result["reasons"])}</h2>'
            '<p class="jg-key"><b class="up">Red</b> raised the risk, <b class="down">blue</b> '
            "lowered it. The figure is how much of the score is gone when that line is taken "
            "out.</p></div>"
            f"{highlighted_posting(fields, result['reasons'])}</div>"
        )
        if state["notes"]:
            notes = "".join(f"<p>{html.escape(note)}</p>" for note in state["notes"])
            st.html(f'<div class="jg-notes">{notes}</div>')
        # Last, so the blocks above keep their place (and do not replay) on the next rerun.
        if st.session_state.pop("show_result", False):
            scroll_to("jg-result", from_title=state["from_title"])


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


def match_html(order: int, row: pd.Series, similarity: float, low: float, high: float) -> str:
    # Locations come as "US, KS, " with empty parts.
    location = ", ".join(part.strip() for part in str(row["location"]).split(",") if part.strip())
    meta = " · ".join(part for part in (location, row["employment_type"], row["industry"]) if part)
    # The pool stores the dataset's own label as "fake" or "real": a fact, not a prediction.
    label = f"labelled {html.escape(str(row['label']))} in the dataset"
    snippet = str(row["snippet"]).rsplit(" ", 1)[0]  # the stored text can stop inside a word
    if row["label"] == "fake":
        label = f'<span class="jg-tag-fake">{label}</span>'
    return (
        f'<article class="jg-match" style="--i:{order}"><div>'
        f'<h3 class="jg-match-title">{html.escape(str(row["title"]))}</h3>'
        f'<p class="jg-meta">{html.escape(meta) or "No location given"}</p>'
        f'<p class="jg-snippet">{html.escape(snippet)}…</p>'
        f'<p class="jg-meta">Similarity to your CV {similarity:.2f}, {label}</p></div>'
        f"{zone_badge_html(float(row['score']), low, high)}</article>"
    )


def cv_tab(low: float, high: float) -> None:
    left, right = st.columns([5, 7], gap="large")
    with left:
        heading(
            "Bring your CV",
            f"JobGuard finds the {MATCHES_SHOWN} closest postings among {N_POOL:,} it never "
            "trained on, and gives each one its risk score.",
        )
        with st.container(key="cv_input"):
            upload = st.file_uploader(
                "CV file (PDF, DOCX or TXT, max 5 MB)", type=["pdf", "docx", "txt"]
            )
            pasted = st.text_area("Or paste the CV text", height=160)
            pressed = st.button("Find matching postings", type="primary", width="stretch")
            st.html(
                '<p class="jg-lede">Your CV is read in memory only. It is not saved, logged or '
                "sent anywhere.</p>"
            )
            if pressed:
                with st.spinner("Comparing your CV with the postings..."):
                    find_matches(upload, pasted)
    with right:
        if "cv_error" in st.session_state:
            st.warning(st.session_state["cv_error"])
            return
        candidates = st.session_state.get("cv_matches")
        if candidates is None:
            st.html(
                '<div class="jg-sheet"><h2 class="jg-h">Matching postings appear here</h2>'
                '<p class="jg-lede">The closest one comes first. A good match can still be a '
                "fake, so the risk score sits next to every title.</p></div>"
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
        st.html(f'<p class="jg-count" id="jg-matches">{count}.</p>')
        st.html("".join(match_html(i, row, sim, low, high) for i, (row, sim) in enumerate(shown)))
        if pressed:  # on a phone the list is below the form: bring it into view once
            scroll_to("jg-matches")


def interval_chart() -> str:
    """Test PR-AUC of each model with its 95% interval, on one scale from 0 to 1."""
    names = {
        "average": "Average, used here",
        "distilbert": "DistilBERT",
        "tfidf_logreg": "TF-IDF + LR",
    }
    rows = []
    for key, name in names.items():
        value = BOOTSTRAP["test"][key]["pr_auc"]
        low, high = BOOTSTRAP["test"][key]["ci95"]
        rows.append(
            f'<div class="jg-ci-row {"app" if key == "average" else ""}"><b>{name}</b>'
            f'<div class="jg-ci-track" role="img" aria-label="95% interval {low:.2f} to '
            f'{high:.2f}"><span class="jg-ci-bar" style="left:{low * 100:.1f}%;'
            f'width:{(high - low) * 100:.1f}%"></span>'
            f'<span class="jg-ci-dot" style="left:{value * 100:.1f}%"></span></div>'
            f"<output>{value:.2f}</output></div>"
        )
    random = RANDOM_PR_AUC
    rows.append(
        '<div class="jg-ci-row"><b>Guessing</b><div class="jg-ci-track">'
        f'<span class="jg-ci-dot" style="left:{random * 100:.1f}%"></span></div>'
        f"<output>{random:.2f}</output></div>"
        '<div class="jg-ci-row"><span></span><div class="jg-ci-scale"><span style="left:0">0</span>'
        '<span style="left:50%">0.5</span><span style="left:100%">1</span></div><span></span></div>'
    )
    return f'<div class="jg-ci">{"".join(rows)}</div>'


def about_tab() -> None:
    method, results = st.columns([5, 7], gap="large")
    fakes = {name: ZONES[name]["fakes"] for name in ("high_risk", "not_sure", "low_risk")}
    validation = BOOTSTRAP["validation"]["average"]["pr_auc"]
    with method:
        st.html(
            """
<h2 class="jg-h">How a posting is scored</h2>
<ol class="jg-method">
<li><b>One text</b>The fields are joined in a fixed order. Empty fields are marked as empty, and
links, e-mails and phone numbers become plain markers.</li>
<li><b>Two readers</b>TF-IDF with logistic regression looks at words. A fine-tuned DistilBERT reads
the first 512 tokens in context. The score is the average of the two.</li>
<li><b>Three zones</b>Two thresholds, chosen on validation data, split the score into low risk, not
sure and high risk.</li>
<li><b>Line by line</b>Each sentence is taken out in turn and the posting is scored again. The
difference is what that sentence did.</li>
<li><b>CV matching</b>The CV and the postings are embedded with all-MiniLM-L6-v2 and ranked by
cosine similarity.</li>
</ol>
"""
        )
    with results:
        st.html(
            f"""
<div class="jg-sheet">
<h2 class="jg-h">Where the {N_FAKE} fakes in the test set ended up</h2>
<div class="jg-fakes">
<div style="flex:{fakes["high_risk"]}"><span class="jg-big">{fakes["high_risk"]}</span>
<span>high risk</span></div>
<div style="flex:{fakes["not_sure"]}"><span class="jg-big">{fakes["not_sure"]}</span>
<span>not sure</span></div>
<div style="flex:{fakes["low_risk"]}"><span class="jg-big">{fakes["low_risk"]}</span>
<span>missed</span></div>
</div>
<p class="jg-lede">Missed means the score was in the low-risk zone. The test set was scored once,
after every choice was made.</p>
</div>
"""
        )
        st.html(
            f"""
<div class="jg-sheet">
<h2 class="jg-h">How well the models rank fakes</h2>
<p class="jg-lede">PR-AUC on the test set, with 95% intervals. The intervals overlap, so the lead of
the average is likely but not proven. On validation data the average reached {validation:.2f}.</p>
{interval_chart()}
</div>
"""
        )
        st.html(
            """
<div class="jg-sheet">
<h2 class="jg-h">What it cannot do</h2>
<p class="jg-lede">A fake with a well-written company profile is the hardest case. The postings are
from 2012 to 2014 and in English, so newer tricks are unknown to the models. Use the score to decide
what to check, not whom to trust.</p>
</div>
"""
        )


def scored_risk() -> float | None:
    state = st.session_state.get("posting_result")
    return state["result"]["score"] if state and not state["errors"] else None


st.set_page_config(
    page_title="JobGuard: is this job posting real?",
    page_icon=str(WEBAPP / "static" / "favicon.png"),
    layout="wide",
)
st.html(f"<style>{(WEBAPP / 'app.css').read_text(encoding='utf-8')}</style>")
st.html(
    f'<header class="jg-top"><div class="jg-brand">{MARK}<span>JobGuard</span></div>'
    f'<nav aria-label="Project links"><a href="{GITHUB}" target="_blank" rel="noopener">Code</a>'
    f'<a href="{MODELS_PAGE}" target="_blank" rel="noopener">Models</a></nav></header>'
)
with st.container(key="hero"):
    title, picture = st.columns([5, 7], gap="large")
    with title:
        st.html(
            '<h1 class="jg-title">Is this job posting real?</h1>'
            '<p class="jg-sub">Paste it below. Two models score the risk of fraud and mark the '
            "lines that gave it away.</p>"
        )
        # A wrapping row, so the two examples stay side by side on a phone too.
        with st.container(horizontal=True, gap="small", key="examples"):
            for i, example in enumerate(EXAMPLES):
                st.button(
                    f"Try a {example['label']} one",
                    on_click=use_example,
                    args=(i,),
                    type="primary" if i == 0 else "secondary",
                    width="content",
                )
    with picture:
        score_map(
            data={
                **SCORE_MAP,
                "low": TEST_RESULTS["thresholds_from_validation"]["low"],
                "high": TEST_RESULTS["thresholds_from_validation"]["high"],
                "mine": scored_risk(),
            },
            key="score_map",
        )

check, match, about = st.tabs(["Check a posting", "Match my CV", "How it works"])
with check:
    # Loaded inside the first tab so the title row is drawn before the models load.
    predictor = load_predictor()
    posting_tab(predictor)
with match:
    cv_tab(predictor.thresholds["low"], predictor.thresholds["high"])
with about:
    about_tab()
st.html(
    '<p class="jg-foot">A Deep Learning course project at Vizja University by Berke Arda Türk. '
    "Data: Employment Scam Aegean Dataset (EMSCAD), University of the Aegean, CC0. "
    f'<a href="{GITHUB}" target="_blank" rel="noopener">Code on GitHub</a></p>'
)
