"""Unit tests for the three-zone thresholds."""

import numpy as np

from jobguard.thresholds import (
    HIGH,
    LOW,
    UNSURE,
    choose_thresholds,
    threshold_for_precision,
    zone,
    zone_report,
)

Y = np.array([0, 0, 0, 0, 0, 1, 0, 1, 1, 1])
SCORES = np.array([0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.6, 0.7, 0.8, 0.9])


def test_threshold_for_precision_reaches_target():
    # From 0.7 upwards all three predictions are fake -> precision 1.0
    assert threshold_for_precision(Y, SCORES, 1.0) == 0.7


def test_choose_thresholds_orders_low_below_high():
    low, high = choose_thresholds(Y, SCORES, min_precision=1.0, min_recall=1.0)
    assert low == 0.3
    assert high == 0.7
    assert low <= high


def test_zone_boundaries():
    assert zone(0.7, 0.3, 0.7) == HIGH
    assert zone(0.5, 0.3, 0.7) == UNSURE
    assert zone(0.29, 0.3, 0.7) == LOW


def test_zone_report_counts_every_posting_once():
    report = zone_report(Y, SCORES, 0.3, 0.7)
    assert sum(z["postings"] for z in report.values()) == len(Y)
    assert report[HIGH]["fakes"] == 3
    assert report[LOW]["fakes"] == 0
