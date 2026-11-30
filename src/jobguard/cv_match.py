"""CV matching: read a CV, turn it into a sentence embedding and find the closest postings.

Embeddings come from all-MiniLM-L6-v2, a small sentence-embedding model (384 numbers per text).
Text meaning is compared with cosine similarity: vectors are L2-normalised, so the dot product
is the cosine. Posting embeddings are computed once, offline (scripts/build_cv_index.py); the app
only embeds the uploaded CV. The CV is processed in memory and never written anywhere.
"""

from __future__ import annotations

import io
import re
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBED_MAX_TOKENS = 256  # the model was trained on inputs up to 256 tokens
CHUNK_WORDS = 150  # a long CV is cut into pieces that fit, and their embeddings averaged
MAX_CV_BYTES = 5_000_000
MIN_CV_WORDS = 30
SUPPORTED = (".pdf", ".docx", ".txt")

_SPACES = re.compile(r"\s+")


def read_cv(filename: str, data: bytes) -> str:
    """Plain text of a PDF, DOCX or TXT file. Raises ValueError for anything else."""
    suffix = Path(filename).suffix.lower()
    if len(data) > MAX_CV_BYTES:
        raise ValueError("The file is larger than 5 MB.")
    if suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
    elif suffix == ".docx":
        import docx

        document = docx.Document(io.BytesIO(data))
        text = "\n".join(paragraph.text for paragraph in document.paragraphs)
    elif suffix == ".txt":
        text = data.decode("utf-8", errors="ignore")
    else:
        raise ValueError(f"Unsupported file type. Please upload one of: {', '.join(SUPPORTED)}.")
    return _SPACES.sub(" ", text).strip()


def chunk_words(text: str, size: int = CHUNK_WORDS) -> list[str]:
    """Split a text into pieces of at most `size` words."""
    words = text.split()
    return [" ".join(words[i : i + size]) for i in range(0, len(words), size)]


def top_matches(query: np.ndarray, matrix: np.ndarray, k: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Indices and cosine similarities of the k rows of `matrix` closest to `query`.

    Both must be L2-normalised, so the dot product equals the cosine similarity.
    """
    similarities = matrix @ query
    order = np.argsort(-similarities)[:k]
    return order, similarities[order]


class Embedder:
    """Mean-pooled sentence embeddings, as in the sentence-transformers model card."""

    def __init__(self, name: str = EMBED_MODEL, device: str = "cpu") -> None:
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name).to(device).eval()
        self.device = device

    @torch.inference_mode()
    def encode(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        vectors = []
        for start in range(0, len(texts), batch_size):
            batch = self.tokenizer(
                texts[start : start + batch_size],
                truncation=True,
                max_length=EMBED_MAX_TOKENS,
                padding=True,
                return_tensors="pt",
            ).to(self.device)
            tokens = self.model(**batch).last_hidden_state
            # Average the token vectors, ignoring padding.
            mask = batch["attention_mask"].unsqueeze(-1).float()
            pooled = (tokens * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
            vectors.append(torch.nn.functional.normalize(pooled, dim=1).cpu().numpy())
        return np.concatenate(vectors).astype(np.float32)

    def encode_document(self, text: str) -> np.ndarray:
        """One vector for a long text: the normalised mean of its chunk embeddings."""
        mean = self.encode(chunk_words(text)).mean(axis=0)
        return (mean / np.linalg.norm(mean)).astype(np.float32)
