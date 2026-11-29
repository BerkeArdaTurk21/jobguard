"""JobGuard web app (Gradio). Paste a job posting, get a fraud risk score and the sentences
that raised it.

Run locally:   uv run python app.py
On Hugging Face Spaces this file is the entry point. Models are read from ./models when it
exists (local training output), otherwise downloaded once from the Hugging Face Hub repo in
JOBGUARD_MODEL_REPO.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))  # lets the Space import jobguard without installing it

import gradio as gr  # noqa: E402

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
EXAMPLES = json.loads((ROOT / "app_examples.json").read_text(encoding="utf-8"))

CSS = """
.jg-card {border-radius: 12px; padding: 16px 20px; border: 2px solid;}
.jg-card p {margin: 6px 0 0 0;}
.jg-zone {font-size: 1.6rem; font-weight: 700;}
.jg-score {font-size: 1.05rem; opacity: 0.85;}
.jg-small {font-size: 0.85rem; opacity: 0.75;}
.jg-high_risk {border-color: #c62828; background: rgba(198, 40, 40, 0.08);}
.jg-not_sure {border-color: #ef8f00; background: rgba(239, 143, 0, 0.08);}
.jg-low_risk {border-color: #2e7d32; background: rgba(46, 125, 50, 0.08);}
/* Gradio breaks highlighted text inside words; keep words whole. */
.jg-hl .token-container, .jg-hl .textfield, .jg-hl .textfield span {
    word-break: normal !important; overflow-wrap: anywhere;
}
"""


def models_dir() -> Path:
    local = ROOT / "models"
    if (local / "distilbert").exists() and (local / "thresholds.json").exists():
        return local
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(MODEL_REPO))


PREDICTOR = Predictor(models_dir())


def analyse(title, company_profile, requirements, benefits, description):
    fields = {
        "title": title,
        "company_profile": company_profile,
        "requirements": requirements,
        "benefits": benefits,
        "description": description,
    }
    errors = validate(fields)
    if errors:
        message = "<br>".join(errors)
        return (
            f'<div class="jg-card jg-not_sure"><b>Cannot check this yet.</b><p>{message}</p></div>',
            "",
            [],
            "",
        )

    result = PREDICTOR.predict(fields)
    n_tokens = len(PREDICTOR.tokenizer(build_text(fields))["input_ids"])
    notes = notices(fields, n_tokens, MAX_LEN)
    notes_md = "\n".join(f"- {note}" for note in notes)
    return (
        verdict_html(result),
        reasons_markdown(result["reasons"]),
        highlighted_posting(fields, result["reasons"]),
        notes_md,
    )


with gr.Blocks(title="JobGuard", analytics_enabled=False) as demo:
    gr.Markdown(
        "# JobGuard\n"
        "Paste a job posting to check how likely it is to be fake. Only the description is "
        "required. The posting is processed in memory and not stored.\n\n"
        "A Deep Learning course project (Vizja University): DistilBERT and TF-IDF trained "
        "on the EMSCAD dataset. It gives a risk estimate, not a verdict."
    )
    with gr.Row():
        with gr.Column(scale=1):
            inputs = [
                gr.Textbox(label=FIELD_LABELS["title"], lines=1),
                gr.Textbox(label=FIELD_LABELS["company_profile"] + " (optional)", lines=3),
                gr.Textbox(label=FIELD_LABELS["requirements"] + " (optional)", lines=3),
                gr.Textbox(label=FIELD_LABELS["benefits"] + " (optional)", lines=2),
                gr.Textbox(label=FIELD_LABELS["description"] + " (required)", lines=8),
            ]
            with gr.Row():
                clear = gr.ClearButton(value="Clear")
                submit = gr.Button("Check posting", variant="primary")
            gr.Examples(
                examples=[[e["fields"][f] for f in config.TEXT_FIELDS] for e in EXAMPLES],
                inputs=inputs,
                example_labels=[
                    f"Validation posting {e['job_id']} (labelled {e['label']})" for e in EXAMPLES
                ],
            )
        with gr.Column(scale=1):
            verdict = gr.HTML()
            reasons = gr.Markdown()
            highlighted = gr.HighlightedText(
                label="Posting with highlighted sentences",
                color_map={"raises risk": "red", "lowers risk": "green"},
                combine_adjacent=False,
                show_legend=True,
                elem_classes=["jg-hl"],
            )
            notes = gr.Markdown()
    outputs = [verdict, reasons, highlighted, notes]
    clear.add(inputs + outputs)
    submit.click(analyse, inputs=inputs, outputs=outputs)


if __name__ == "__main__":
    demo.launch(css=CSS)
