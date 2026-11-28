"""Prediction and explanation for one job posting, on CPU (as in the deployed app).

Score: the average of the TF-IDF baseline and DistilBERT fake-probabilities (chosen on
validation, see scripts/choose_thresholds.py), mapped to low risk / not sure / high risk.

Explanation (sentence occlusion): remove one sentence at a time, score the posting again,
and see how much the risk drops. A sentence whose removal lowers the risk a lot is one the
models relied on. All shortened versions are scored together in one batch.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import joblib
import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from jobguard import config
from jobguard.data import build_text, clean_field
from jobguard.thresholds import zone
from jobguard.transformer import MAX_LEN

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n+")
MIN_SENTENCE_CHARS = 15


def split_units(fields: dict[str, object]) -> list[tuple[str, str]]:
    """(field, sentence) pairs in input order. Very short fragments are skipped."""
    units = []
    for name in config.TEXT_FIELDS:
        text = clean_field(fields.get(name))
        for sentence in _SENTENCE_END.split(text):
            sentence = sentence.strip()
            if len(sentence) >= MIN_SENTENCE_CHARS:
                units.append((name, sentence))
    return units


def without_unit(fields: dict[str, object], unit: tuple[str, str]) -> dict[str, object]:
    """Copy of the fields with one sentence removed from its field."""
    name, sentence = unit
    shortened = dict(fields)
    shortened[name] = clean_field(fields.get(name)).replace(sentence, " ", 1)
    return shortened


class Predictor:
    def __init__(self, models_dir: Path = config.PROJECT_ROOT / "models") -> None:
        self.tokenizer = AutoTokenizer.from_pretrained(models_dir / "distilbert")
        self.model = AutoModelForSequenceClassification.from_pretrained(models_dir / "distilbert")
        self.model.eval()
        self.baseline = joblib.load(models_dir / "baseline.joblib")
        self.thresholds = json.loads((models_dir / "thresholds.json").read_text())

    @torch.inference_mode()
    def _distilbert(self, texts: list[str], batch_size: int = 8) -> np.ndarray:
        scores = []
        for start in range(0, len(texts), batch_size):
            batch = self.tokenizer(
                texts[start : start + batch_size],
                truncation=True,
                max_length=MAX_LEN,
                padding=True,
                return_tensors="pt",
            )
            logits = self.model(**batch).logits
            scores.append(torch.softmax(logits, dim=-1)[:, 1].numpy())
        return np.concatenate(scores)

    def score_texts(self, texts: list[str]) -> np.ndarray:
        """Average fake-probability of the two models (the scorer chosen on validation)."""
        baseline = self.baseline.predict_proba(texts)[:, 1]
        return (baseline + self._distilbert(texts)) / 2

    def predict(self, fields: dict[str, object], max_units: int = 20) -> dict:
        """Risk score, zone and the sentences that raised the risk most."""
        score = float(self.score_texts([build_text(fields)])[0])
        units = split_units(fields)[:max_units]
        reasons = []
        if units:
            shortened = [build_text(without_unit(fields, unit)) for unit in units]
            drops = score - self.score_texts(shortened)
            for (name, sentence), drop in sorted(
                zip(units, drops, strict=True), key=lambda pair: -pair[1]
            ):
                reasons.append({"field": name, "sentence": sentence, "risk_drop": float(drop)})
        empty = [name for name in config.TEXT_FIELDS if not clean_field(fields.get(name))]
        return {
            "score": score,
            "zone": zone(score, self.thresholds["low"], self.thresholds["high"]),
            "thresholds": {"low": self.thresholds["low"], "high": self.thresholds["high"]},
            "reasons": reasons,
            "empty_fields": empty,
            "sentences_checked": len(units),
        }
