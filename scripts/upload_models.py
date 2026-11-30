"""Upload the trained models and the model card to the Hugging Face Hub (public repo).

The Streamlit app downloads the models from this repo when it runs in the cloud.
Needs a Hugging Face login with write access (`hf auth login`).

Usage:
    uv run python scripts/upload_models.py
"""

from __future__ import annotations

from huggingface_hub import HfApi

from jobguard import config

MODEL_REPO = "1Mood/jobguard-models"
ROOT = config.PROJECT_ROOT


def main() -> None:
    api = HfApi()
    api.create_repo(MODEL_REPO, repo_type="model", exist_ok=True)
    api.upload_folder(
        repo_id=MODEL_REPO,
        folder_path=ROOT / "models",
        allow_patterns=["distilbert/*", "baseline.joblib", "thresholds.json", "cv_index/*"],
        commit_message="Upload JobGuard models",
    )
    api.upload_file(
        repo_id=MODEL_REPO,
        path_or_fileobj=ROOT / "deploy" / "model_card.md",
        path_in_repo="README.md",
        commit_message="Update model card",
    )
    print(f"Models: https://huggingface.co/{MODEL_REPO}")


if __name__ == "__main__":
    main()
