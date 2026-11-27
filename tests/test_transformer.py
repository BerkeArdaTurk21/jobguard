"""Unit tests for the small pure helpers of the training loop (no model download)."""

import numpy as np
import pytest

from jobguard.transformer import class_weights, total_training_steps, warmup_linear


def test_class_weights_give_rare_class_more_weight():
    labels = np.array([0] * 95 + [1] * 5)
    weights = class_weights(labels)
    assert weights[1] > weights[0]
    # n / (2 * count): 100 / 10 = 10 for fake, 100 / 190 for real
    assert weights[1].item() == pytest.approx(10.0)
    assert weights[0].item() == pytest.approx(100 / 190)


def test_warmup_linear_rises_then_falls():
    factor = warmup_linear(total_steps=100, warmup_steps=10)
    assert factor(0) == pytest.approx(0.1)
    assert factor(9) == pytest.approx(1.0)
    assert factor(10) == pytest.approx(1.0)
    assert factor(55) == pytest.approx(0.5)
    assert factor(100) == 0.0


def test_total_training_steps_rounds_up_partial_batches():
    assert total_training_steps(n_examples=33, batch_size=16, epochs=2) == 6
