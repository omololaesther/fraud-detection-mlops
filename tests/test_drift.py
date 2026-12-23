"""Drift detector tests."""
from __future__ import annotations

import pandas as pd

from fraud_detection.drift import detect_drift
from fraud_detection.preprocessing import NUMERIC_FEATURES


def test_identical_distributions_no_alert(small_dataset):
    result = detect_drift(small_dataset, small_dataset, features=NUMERIC_FEATURES)
    assert not result.alert
    assert result.max_psi < 0.01


def test_shifted_amount_triggers_warn_or_alert(small_dataset):
    current = small_dataset.copy()
    current["Amount"] = current["Amount"] + 100  # large shift
    result = detect_drift(small_dataset, current, features=["Amount"])
    assert result.per_feature_psi["Amount"] > 0.10


def test_strong_global_shift_fires_alert(small_dataset):
    current = small_dataset.copy()
    for col in NUMERIC_FEATURES:
        current[col] = current[col] + current[col].std() * 2
    result = detect_drift(small_dataset, current)
    assert result.alert
    assert result.max_psi >= 0.25
