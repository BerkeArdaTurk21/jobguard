"""Upload the trained models to the Hugging Face Hub and the app to Hugging Face Spaces.

Needs a Hugging Face login with write access (`hf auth login`). Both repos are public.

Usage:
    uv run python scripts/deploy_hf.py              # models and app
    uv run python scripts/deploy_hf.py --app-only   # only the app code (after a code change)
"""

from __future__ import annotations

import argparse

from huggingface_hub import CommitOperationAdd, HfApi

from jobguard import config

MODEL_REPO = "1Mood/jobguard-models"
SPACE_REPO = "1Mood/jobguard"
ROOT = config.PROJECT_ROOT

# Files the Space needs: the app, its examples and the library code it imports.
SPACE_FILES = {
    "app.py": ROOT / "app.py",
    "app_examples.json": ROOT / "app_examples.json",
    "requirements.txt": ROOT / "deploy" / "space" / "requirements.txt",
    "README.md": ROOT / "deploy" / "space" / "README.md",
    **{
        f"src/jobguard/{path.name}": path
        for path in sorted((ROOT / "src" / "jobguard").glob("*.py"))
    },
}


def upload_models(api: HfApi) -> None:
    api.create_repo(MODEL_REPO, repo_type="model", exist_ok=True)
    api.upload_folder(
        repo_id=MODEL_REPO,
        folder_path=ROOT / "models",
        allow_patterns=["distilbert/*", "baseline.joblib", "thresholds.json"],
        commit_message="Upload JobGuard models",
    )
    api.upload_file(
        repo_id=MODEL_REPO,
        path_or_fileobj=ROOT / "deploy" / "model_card.md",
        path_in_repo="README.md",
        commit_message="Add model card",
    )
    print(f"Models: https://huggingface.co/{MODEL_REPO}")


def upload_app(api: HfApi) -> None:
    api.create_repo(SPACE_REPO, repo_type="space", space_sdk="gradio", exist_ok=True)
    operations = [
        CommitOperationAdd(path_in_repo=name, path_or_fileobj=path)
        for name, path in SPACE_FILES.items()
    ]
    api.create_commit(
        repo_id=SPACE_REPO,
        repo_type="space",
        operations=operations,
        commit_message="Deploy JobGuard app",
    )
    print(f"App: https://huggingface.co/spaces/{SPACE_REPO}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--app-only", action="store_true")
    args = parser.parse_args()
    api = HfApi()
    if not args.app_only:
        upload_models(api)
    upload_app(api)


if __name__ == "__main__":
    main()
