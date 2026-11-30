"""Tests for CV reading and matching helpers (no embedding model needed)."""

import io

import numpy as np
import pytest

from jobguard.cv_match import chunk_words, read_cv, top_matches


def test_read_txt_collapses_whitespace():
    assert read_cv("cv.txt", b"Python\n\n  SQL\tExcel") == "Python SQL Excel"


def test_read_docx():
    import docx

    document = docx.Document()
    document.add_paragraph("Data analyst")
    document.add_paragraph("Python and SQL")
    buffer = io.BytesIO()
    document.save(buffer)
    assert read_cv("cv.DOCX", buffer.getvalue()) == "Data analyst Python and SQL"


def test_unsupported_type_is_rejected():
    with pytest.raises(ValueError, match="Unsupported"):
        read_cv("cv.png", b"...")


def test_too_large_file_is_rejected():
    with pytest.raises(ValueError, match="5 MB"):
        read_cv("cv.txt", b"a" * 5_000_001)


def test_chunk_words_splits_long_text():
    chunks = chunk_words(" ".join(str(i) for i in range(350)), size=150)
    assert [len(c.split()) for c in chunks] == [150, 150, 50]


def test_top_matches_orders_by_cosine():
    matrix = np.array([[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]])
    order, sims = top_matches(np.array([0.0, 1.0]), matrix, k=2)
    assert order.tolist() == [1, 2]
    assert sims.tolist() == pytest.approx([1.0, 0.8])
