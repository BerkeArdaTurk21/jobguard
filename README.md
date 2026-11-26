# JobGuard

Detecting fake job postings with a fine-tuned transformer.

> Work in progress. This is a Deep Learning course project at Vizja University.

## What it does

Paste a job posting and JobGuard gives a risk score for how likely it is to be fraudulent,
shows which sentences raised the score, and says "not sure" when the model is uncertain.
A second feature matches an uploaded CV to postings and shows the fraud risk of each match.

## Approach

| Step | Method |
|---|---|
| Data | EMSCAD, about 18,000 postings, fewer than 900 fraudulent ([data/README.md](data/README.md)) |
| Leakage control | Exact-duplicate removal, near-duplicate and company grouping, group-aware stratified split |
| Baseline | TF-IDF + logistic regression with class weights |
| Main model | DistilBERT fine-tuned with class weights (PyTorch, plain training loop) |
| Metrics | Precision, recall, F1, precision-recall curve and PR-AUC on a held-out test set |
| Uncertainty | Two thresholds chosen on the validation set; scores in between are reported as "not sure" |
| Explanation | Sentence occlusion: remove one sentence at a time and measure how the risk changes |
| App | Gradio, deployed on Hugging Face Spaces |

## Setup

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

## Reproduce

```bash
# 1. Put fake_job_postings.csv into data/raw/ (see data/README.md)
uv run python scripts/prepare_data.py
# 2. Run the tests
uv run pytest
```

More steps (training, evaluation, app) will be added as the project grows.

## Project structure

```
src/jobguard/     library code (data preparation, models, explanation)
scripts/          command-line entry points
tests/            unit tests
data/             raw and processed data (not committed)
```

## Data and licence

- Code: MIT licence ([LICENSE](LICENSE)).
- Data: Employment Scam Aegean Dataset (EMSCAD), CC0 on Kaggle, created by the Laboratory of
  Information & Communication Systems Security, University of the Aegean.
