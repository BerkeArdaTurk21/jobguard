# Data

The data files are not stored in this repository. Download them yourself.

## Source

**Employment Scam Aegean Dataset (EMSCAD)**, published on Kaggle as
"Real or Fake: Fake JobPosting Prediction":
https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction

- File: `fake_job_postings.csv` (about 18,000 postings, 18 columns, target column `fraudulent`)
- Licence on Kaggle: CC0 1.0 (Public Domain)
- Original authors: Laboratory of Information & Communication Systems Security,
  University of the Aegean (http://emscad.samos.aegean.gr/)

## Steps

1. Download `fake_job_postings.csv` from the Kaggle page above.
2. Put it at `data/raw/fake_job_postings.csv`.
3. Run `uv run python scripts/prepare_data.py`.
   This writes `data/processed/{train,val,test}.parquet` and `data/processed/split_report.json`.

## What the preparation does

1. Builds one text per posting from the five text fields
   (title, company profile, description, requirements, benefits).
   Empty fields become `[EMPTY]` so the model can see that a field is missing.
2. Removes exact duplicates (same normalised text). Duplicates whose labels disagree are dropped.
3. Groups near-duplicate postings (TF-IDF cosine similarity >= 0.9) and postings that share the
   same company profile.
4. Splits the groups 70 / 15 / 15 into train, validation and test, keeping the fraud rate the same
   in each part. A group never appears in two parts, so the test score is not inflated by copies
   of training postings.
