"""Project-wide constants: paths, random seed and the text fields used by the model."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_CSV = DATA_DIR / "raw" / "fake_job_postings.csv"
PROCESSED_DIR = DATA_DIR / "processed"

SEED = 42

LABEL_COL = "fraudulent"
ID_COL = "job_id"

# Text fields, in the order they are joined into one model input.
# The long description goes last: if the input is longer than the model's
# 512-token limit, only the end of the description is cut, not the short fields.
TEXT_FIELDS = ["title", "company_profile", "requirements", "benefits", "description"]

# Section markers shown to the model in front of each field.
FIELD_MARKERS = {
    "title": "[TITLE]",
    "company_profile": "[COMPANY]",
    "requirements": "[REQUIREMENTS]",
    "benefits": "[BENEFITS]",
    "description": "[DESCRIPTION]",
}

# Written in place of an empty field, so the model can see that it is missing.
EMPTY_TOKEN = "[EMPTY]"

# Split sizes: the data is cut into 20 equal folds, 14 / 3 / 3 = 70 / 15 / 15 %.
N_FOLDS = 20
TRAIN_FOLDS = 14
VAL_FOLDS = 3

# Two postings with TF-IDF cosine similarity at or above this value count as near-duplicates.
NEAR_DUP_THRESHOLD = 0.9
