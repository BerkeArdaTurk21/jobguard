"""DistilBERT fine-tuning with a plain PyTorch training loop.

DistilBERT is a smaller BERT (6 instead of 12 layers, about 66M parameters) that was pre-trained
on English text. We add a 2-class output layer on top and train the whole network on job postings.
The loop is written by hand (no Hugging Face Trainer) so every step can be followed and explained.
"""

from __future__ import annotations

import math
import random

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
)

MODEL_NAME = "distilbert-base-uncased"
MAX_LEN = 512  # DistilBERT cannot read more tokens than this; longer postings are cut at the end


def set_seed(seed: int) -> None:
    """Make runs repeatable (same weight initialisation and same batch order)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def class_weights(labels: np.ndarray) -> torch.Tensor:
    """Balanced weights n / (2 * count): the rare fake class gets a much larger weight.

    With 500 fake and 10,465 real training postings this gives about 0.52 for real and
    11.0 for fake, so one missed fake posting costs as much as about 21 wrong real ones.
    """
    counts = np.bincount(labels, minlength=2)
    return torch.tensor(len(labels) / (2 * counts), dtype=torch.float32)


def warmup_linear(total_steps: int, warmup_steps: int):
    """Learning-rate factor: rises from 0 to 1 during warm-up, then falls linearly to 0.

    Starting with a small learning rate keeps the first, still random updates of the new output
    layer from damaging the pre-trained weights.
    """

    def factor(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        return max(0.0, (total_steps - step) / max(1, total_steps - warmup_steps))

    return factor


class PostingDataset(Dataset):
    """Tokenised postings. Tokenisation happens once, here, not in every epoch."""

    def __init__(self, texts: list[str], labels: np.ndarray | None, tokenizer) -> None:
        self.encodings = tokenizer(texts, truncation=True, max_length=MAX_LEN)
        self.labels = labels

    def __len__(self) -> int:
        return len(self.encodings["input_ids"])

    def __getitem__(self, idx: int) -> dict:
        item = {key: values[idx] for key, values in self.encodings.items()}
        if self.labels is not None:
            item["labels"] = int(self.labels[idx])
        return item


def make_loader(texts, labels, tokenizer, batch_size: int, shuffle: bool) -> DataLoader:
    """Batches are padded only to the longest posting in the batch, which saves time."""
    return DataLoader(
        PostingDataset(list(texts), labels, tokenizer),
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=DataCollatorWithPadding(tokenizer),
    )


def load_model_and_tokenizer(name_or_path: str = MODEL_NAME):
    tokenizer = AutoTokenizer.from_pretrained(name_or_path)
    model = AutoModelForSequenceClassification.from_pretrained(name_or_path, num_labels=2)
    return model, tokenizer


def train_one_epoch(model, loader, optimizer, scheduler, loss_fn, device) -> float:
    """One pass over the training data. Returns the mean loss."""
    model.train()  # turns dropout on
    total_loss, n_batches = 0.0, 0
    for step, batch in enumerate(loader):
        batch = {key: value.to(device) for key, value in batch.items()}
        labels = batch.pop("labels")

        # 1. Forward pass: the model turns each posting into 2 scores (logits): real, fake.
        #    autocast runs the maths in bfloat16, which is faster and needs less GPU memory.
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            logits = model(**batch).logits
        # 2. Loss: weighted cross-entropy, so mistakes on fake postings cost more.
        loss = loss_fn(logits.float(), labels)

        # 3. Backward pass: compute how each weight should change to lower the loss.
        optimizer.zero_grad()  # forget the gradients of the previous batch
        loss.backward()
        # 4. Clip very large gradients so one unusual batch cannot destroy the weights.
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        # 5. Update the weights (AdamW) and move the learning rate one step along its schedule.
        optimizer.step()
        scheduler.step()

        total_loss += loss.item()
        n_batches += 1
        if step % 100 == 0:
            print(f"  step {step}/{len(loader)}  loss {loss.item():.4f}", flush=True)
    return total_loss / n_batches


@torch.no_grad()
def predict_scores(model, loader, device) -> np.ndarray:
    """Probability of 'fake' for every posting in the loader (no learning, no dropout)."""
    model.eval()
    scores = []
    for batch in loader:
        batch = {key: value.to(device) for key, value in batch.items() if key != "labels"}
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            logits = model(**batch).logits
        # softmax turns the 2 scores into probabilities that sum to 1; column 1 is "fake"
        scores.append(torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy())
    return np.concatenate(scores)


def total_training_steps(n_examples: int, batch_size: int, epochs: int) -> int:
    return math.ceil(n_examples / batch_size) * epochs
