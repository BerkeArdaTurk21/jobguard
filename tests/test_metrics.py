"""Unit tests for the metric helpers."""

import numpy as np

from jobguard.metrics import at_threshold, best_f1_threshold, summarize, threshold_for_recall

Y = np.array([0, 0, 0, 0, 1, 1])
SCORES = np.array([0.1, 0.2, 0.3, 0.7, 0.6, 0.9])


def test_at_threshold_counts_fake_class():
    result = at_threshold(Y, SCORES, 0.5)
    # Predicted fake: 0.7 (wrong), 0.6 and 0.9 (right) -> precision 2/3, recall 1.
    assert result["precision"] == round(2 / 3, 4)
    assert result["recall"] == 1.0


def test_best_f1_threshold_on_perfect_ranking():
    y = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    assert best_f1_threshold(y, scores) == 0.8


def test_threshold_for_recall_keeps_target_recall():
    threshold = threshold_for_recall(Y, SCORES, target=1.0)
    assert at_threshold(Y, SCORES, threshold)["recall"] == 1.0
    assert threshold == 0.6


def test_summarize_has_expected_keys():
    result = summarize(Y, SCORES)
    assert {"pr_auc", "roc_auc", "chosen", "at_0.5"} <= result.keys()
    assert result["n_fake"] == 2
