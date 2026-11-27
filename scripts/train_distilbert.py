"""Fine-tune DistilBERT on the training set and keep the epoch with the best validation PR-AUC.

The test set is not used here. It is evaluated once, at the end of the project.

Usage:
    uv run python scripts/train_distilbert.py            # full run (about 3 epochs)
    uv run python scripts/train_distilbert.py --smoke    # 300 postings, 1 epoch: checks the code
Outputs:
    models/distilbert/                 best model and tokenizer (not committed)
    models/val_scores_distilbert.npy   validation scores of the best epoch (for thresholds)
    reports/distilbert.json            settings, per-epoch metrics, validation summary
    reports/figures/pr_val_compare.png precision-recall curves of both models on validation
"""

from __future__ import annotations

import argparse
import json
import time

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import PrecisionRecallDisplay  # noqa: E402

from jobguard import config  # noqa: E402
from jobguard.metrics import at_threshold, summarize, threshold_for_recall  # noqa: E402
from jobguard.transformer import (  # noqa: E402
    MAX_LEN,
    MODEL_NAME,
    class_weights,
    load_model_and_tokenizer,
    make_loader,
    predict_scores,
    set_seed,
    total_training_steps,
    train_one_epoch,
    warmup_linear,
)

MODELS_DIR = config.PROJECT_ROOT / "models"
REPORTS_DIR = config.PROJECT_ROOT / "reports"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--warmup", type=float, default=0.1, help="share of steps for warm-up")
    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument("--smoke", action="store_true", help="tiny run to test the code")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}", flush=True)

    train = pd.read_parquet(config.PROCESSED_DIR / "train.parquet")
    val = pd.read_parquet(config.PROCESSED_DIR / "val.parquet")
    if args.smoke:
        train = train.sample(300, random_state=args.seed)
        val = val.sample(200, random_state=args.seed)
        args.epochs = 1
    y_train = train[config.LABEL_COL].to_numpy()
    y_val = val[config.LABEL_COL].to_numpy()

    model, tokenizer = load_model_and_tokenizer(MODEL_NAME)
    model.to(device)
    train_loader = make_loader(train["text"], y_train, tokenizer, args.batch_size, shuffle=True)
    val_loader = make_loader(val["text"], y_val, tokenizer, batch_size=64, shuffle=False)

    weights = class_weights(y_train)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights.to(device))
    # AdamW: Adam with weight decay, the usual optimiser for transformers.
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = total_training_steps(len(train), args.batch_size, args.epochs)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, warmup_linear(total_steps, int(args.warmup * total_steps))
    )

    history, best = [], None
    for epoch in range(1, args.epochs + 1):
        start = time.perf_counter()
        train_loss = train_one_epoch(model, train_loader, optimizer, scheduler, loss_fn, device)
        scores = predict_scores(model, val_loader, device)
        result = summarize(y_val, scores)
        row = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "val_pr_auc": result["pr_auc"],
            "val_best_f1": result["chosen"]["f1"],
            "minutes": round((time.perf_counter() - start) / 60, 1),
        }
        history.append(row)
        print(row, flush=True)
        if best is None or result["pr_auc"] > best["result"]["pr_auc"]:
            best = {"epoch": epoch, "result": result, "scores": scores}
            if not args.smoke:
                model.save_pretrained(MODELS_DIR / "distilbert")
                tokenizer.save_pretrained(MODELS_DIR / "distilbert")
                np.save(MODELS_DIR / "val_scores_distilbert.npy", scores)

    if args.smoke:
        print("Smoke run finished; nothing was saved.")
        return

    scores = best["scores"]
    recall_85 = at_threshold(y_val, scores, threshold_for_recall(y_val, scores, 0.85))
    report = {
        "model": MODEL_NAME,
        "settings": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "warmup": args.warmup,
            "max_len": MAX_LEN,
            "class_weights": [round(w, 3) for w in weights.tolist()],
            "seed": args.seed,
            "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        },
        "selected_on": "val_pr_auc",
        "best_epoch": best["epoch"],
        "history": history,
        "val": best["result"],
        "val_at_recall_0.85": recall_85,
    }
    (REPORTS_DIR / "distilbert.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))

    # Same validation set, both models, one figure.
    baseline = joblib.load(MODELS_DIR / "baseline.joblib")
    baseline_scores = baseline.predict_proba(val["text"])[:, 1]
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    PrecisionRecallDisplay.from_predictions(y_val, baseline_scores, name="TF-IDF + LR", ax=ax)
    PrecisionRecallDisplay.from_predictions(y_val, scores, name="DistilBERT", ax=ax)
    ax.set_title("Validation precision-recall curves")
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "figures" / "pr_val_compare.png", dpi=150)


if __name__ == "__main__":
    main()
