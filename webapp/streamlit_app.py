"""JobGuard web app (Streamlit). Paste a job posting, get a fraud risk estimate and the
sentences that raised it.

Run locally:  uv run streamlit run webapp/streamlit_app.py
On Streamlit Community Cloud this file is the entrypoint and webapp/requirements.txt lists the
packages. Models are read from ./models when it exists (local training output), otherwise
downloaded once from the Hugging Face Hub repo in JOBGUARD_MODEL_REPO.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # lets the cloud app import jobguard without installing it

import streamlit as st  # noqa: E402
import torch  # noqa: E402

from jobguard import config  # noqa: E402
from jobguard.app_logic import (  # noqa: E402
    FIELD_LABELS,
    highlighted_posting,
    notices,
    reasons_markdown,
    validate,
    verdict_html,
)
from jobguard.data import build_text  # noqa: E402
from jobguard.predict import Predictor  # noqa: E402
from jobguard.transformer import MAX_LEN  # noqa: E402

MODEL_REPO = os.environ.get("JOBGUARD_MODEL_REPO", "1Mood/jobguard-models")
EXAMPLES = json.loads((Path(__file__).parent / "examples.json").read_text(encoding="utf-8"))

CSS = """
<style>
.jg-card {border-radius: 12px; padding: 16px 20px; border: 2px solid; margin-bottom: 12px;}
.jg-card p {margin: 6px 0 0 0;}
.jg-zone {font-size: 1.6rem; font-weight: 700;}
.jg-score {font-size: 1.05rem; opacity: 0.85;}
.jg-small {font-size: 0.85rem; opacity: 0.75;}
.jg-high_risk {border-color: #c62828; background: rgba(198, 40, 40, 0.08);}
.jg-not_sure {border-color: #ef8f00; background: rgba(239, 143, 0, 0.08);}
.jg-low_risk {border-color: #2e7d32; background: rgba(46, 125, 50, 0.08);}
.jg-field {margin-bottom: 10px;}
.jg-label {font-size: 0.8rem; font-weight: 700; text-transform: uppercase; opacity: 0.7;}
.jg-field p {margin: 2px 0 0 0; line-height: 1.6;}
mark.jg-up {background: rgba(198, 40, 40, 0.25); color: inherit; padding: 1px 2px;}
mark.jg-down {background: rgba(46, 125, 50, 0.25); color: inherit; padding: 1px 2px;}
</style>
"""


@st.cache_resource(show_spinner="Loading the models (first start takes about a minute)...")
def load_predictor() -> Predictor:
    torch.set_num_threads(2)
    local = ROOT / "models"
    if (local / "distilbert").exists() and (local / "thresholds.json").exists():
        return Predictor(local)
    from huggingface_hub import snapshot_download

    return Predictor(Path(snapshot_download(MODEL_REPO)))


def fill_example(index: int) -> None:
    for name in config.TEXT_FIELDS:
        st.session_state[name] = EXAMPLES[index]["fields"][name]


st.set_page_config(page_title="JobGuard", page_icon="🛡️", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)
st.title("JobGuard")
st.write(
    "Paste a job posting to check how likely it is to be fake. Only the description is "
    "required. The posting is processed in memory and not stored."
)
st.caption(
    "A Deep Learning course project (Vizja University): DistilBERT and TF-IDF trained on the "
    "EMSCAD dataset. It gives a risk estimate, not a verdict. "
    "[Code on GitHub](https://github.com/BerkeArdaTurk21/jobguard)"
)

predictor = load_predictor()
left, right = st.columns(2, gap="large")

with left:
    st.write("**Try an example** (postings from the validation set):")
    buttons = st.columns(len(EXAMPLES))
    for i, example in enumerate(EXAMPLES):
        buttons[i].button(
            f"Posting {example['job_id']} (labelled {example['label']})",
            on_click=fill_example,
            args=(i,),
            use_container_width=True,
        )
    with st.form("posting"):
        st.text_input(FIELD_LABELS["title"], key="title")
        st.text_area(FIELD_LABELS["company_profile"] + " (optional)", key="company_profile")
        st.text_area(FIELD_LABELS["requirements"] + " (optional)", key="requirements")
        st.text_area(FIELD_LABELS["benefits"] + " (optional)", key="benefits", height=90)
        st.text_area(FIELD_LABELS["description"] + " (required)", key="description", height=220)
        submitted = st.form_submit_button("Check posting", type="primary")

with right:
    if not submitted:
        st.info("The result appears here.")
    else:
        fields = {name: st.session_state.get(name, "") for name in config.TEXT_FIELDS}
        errors = validate(fields)
        if errors:
            st.warning("**Cannot check this yet.**\n\n" + "\n\n".join(errors))
        else:
            with st.spinner("Scoring the posting and each sentence..."):
                result = predictor.predict(fields)
            n_tokens = len(predictor.tokenizer(build_text(fields))["input_ids"])
            st.markdown(verdict_html(result), unsafe_allow_html=True)
            st.markdown(reasons_markdown(result["reasons"]))
            for note in notices(fields, n_tokens, MAX_LEN):
                st.caption("ℹ️ " + note)
            st.write(
                "**Posting with highlighted sentences** (red raises the risk, green lowers it):"
            )
            st.markdown(highlighted_posting(fields, result["reasons"]), unsafe_allow_html=True)
