# JobGuard

Detecting fake job postings with a fine-tuned transformer.

**Live app: [berketurk-jobguard-fake-jobs.streamlit.app](https://berketurk-jobguard-fake-jobs.streamlit.app)**
(free hosting; after 12 hours without visitors the app sleeps and wakes up with one click).
Models: [huggingface.co/1Mood/jobguard-models](https://huggingface.co/1Mood/jobguard-models).

> A Deep Learning course project at Vizja University.

## What it does

Paste a job posting and JobGuard gives a risk score for how likely it is to be fraudulent,
shows which sentences raised the score, and says "not sure" when the model is uncertain.
A second feature matches an uploaded CV (PDF, DOCX or TXT) to 4,689 held-out postings and shows
the fraud risk of each match. Postings and CVs are processed in memory and never stored.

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
| CV matching | all-MiniLM-L6-v2 sentence embeddings, cosine similarity against precomputed posting vectors |
| App | Streamlit on Streamlit Community Cloud; models hosted on the Hugging Face Hub ([1Mood/jobguard-models](https://huggingface.co/1Mood/jobguard-models)) |

## Results

Models, the scorer (average of both models) and the two thresholds were all chosen on the
validation set. The test set was then evaluated **once** (`scripts/evaluate_test.py`, which
refuses to run again). Details: [reports/test_results.md](reports/test_results.md).

| PR-AUC | Validation (2,344 postings, 103 fake) | Test (2,345 postings, 104 fake) |
|---|---|---|
| TF-IDF + logistic regression | 0.676 | 0.595 |
| DistilBERT | 0.713 | 0.604 |
| Average of both (used by the app) | **0.744** | **0.630** |

A random scorer would get about 0.04 (the share of fake postings). On test, with the
validation thresholds:

- 84.6% of fakes score above the low-risk threshold (target set on validation: 85%).
- Precision in the high-risk zone is 0.75 (target: 0.80); 49% of fakes land there.
- 13.5% of postings are "not sure".

The drop from validation to test is expected: everything was tuned on validation, and the
group split keeps near-copies of test postings out of training.

## Error analysis

Full report: [reports/error_analysis.md](reports/error_analysis.md)
(`uv run python scripts/error_analysis.py`).

- **Not only a length detector.** Fakes are shorter (median 285 vs 532 tokens), but length
  alone gives PR-AUC 0.18. Inside each length bucket the model stays far above chance
  (0.92 / 0.63 / 0.55 against base rates 0.17 / 0.05 / 0.01).
- **Weak spot: a filled company profile.** Inside postings with an empty company profile the
  PR-AUC is 0.90; inside postings with a filled one it is only 0.17 (base rate 0.01). A fake
  posting with a believable company text is the hardest case, and the app says so.
- **Missed fakes look like normal office or IT jobs.** 15 fakes scored low risk; 73% of them
  have a company profile and their median length is 469 tokens. DistilBERT gives them about
  0.001, which is why the average with TF-IDF helps.
- **False alarms are short real postings without a company profile** (81%), often with an
  hourly wage in the title. DistilBERT is very confident on them (about 0.99).
- The two models catch different fakes: at 0.5, 11 fakes are caught only by TF-IDF and 6 only
  by DistilBERT.

## Setup

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

## Reproduce

```bash
# 1. Put fake_job_postings.csv into data/raw/ (see data/README.md)
uv run python scripts/prepare_data.py
# 2. Train and choose thresholds (DistilBERT needs a GPU, about 8 minutes on an RTX 4060)
uv run python scripts/train_baseline.py
uv run python scripts/train_distilbert.py
uv run python scripts/choose_thresholds.py
# 3. Error analysis on validation, then the one-time test evaluation and the CV matching pool
uv run python scripts/error_analysis.py
uv run python scripts/evaluate_test.py
uv run python scripts/build_cv_index.py
# 4. Run the tests
uv run pytest
# 5. Start the app at http://localhost:8501 (CPU is enough)
uv run streamlit run webapp/streamlit_app.py
# 6. (maintainer) upload the models to the Hugging Face Hub for the cloud app
uv run python scripts/upload_models.py
```

The app checks the input first: the description is required (at least 20 words), very long
fields are refused, and text that does not look like English is refused because the models
were trained on English postings only. Nothing you paste is stored.

The test-set evaluation step will be added next.

## Project structure

```
src/jobguard/     library code (data preparation, models, thresholds, explanation, app helpers)
scripts/          command-line entry points (prepare, train, thresholds, error analysis, upload)
webapp/           Streamlit app, its examples and its CPU-only requirements for the cloud
tests/            unit tests
reports/          metrics, error analysis and figures
deploy/           model card for the Hugging Face Hub
data/             raw and processed data (not committed)
models/           trained models (not committed; on the Hugging Face Hub)
```

## Data and licence

- Code: MIT licence ([LICENSE](LICENSE)).
- Data: Employment Scam Aegean Dataset (EMSCAD), CC0 on Kaggle, created by the Laboratory of
  Information & Communication Systems Security, University of the Aegean.
