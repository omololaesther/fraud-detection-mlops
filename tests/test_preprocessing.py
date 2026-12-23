"""Data validation + preprocessing tests."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fraud_detection.preprocessing import (
    NUMERIC_FEATURES,
    build_preprocessing_pipeline,
    ensure_feature_order,
    split_X_y,
    validate_input_frame,
)


def test_valid_frame_passes(small_dataset):
    result = validate_input_frame(small_dataset, require_target=True)
    assert result.ok, result.message
    assert result.n_rows == len(small_dataset)


def test_missing_column_fails(small_dataset):
    df = small_dataset.drop(columns=["V1"])
    result = validate_input_frame(df, require_target=False)
    assert not result.ok
    assert "V1" in result.message


def test_empty_frame_fails():
    result = validate_input_frame(pd.DataFrame(columns=NUMERIC_FEATURES))
    assert not result.ok
    assert "Empty" in result.message


def test_fully_nan_column_fails(small_dataset):
    df = small_dataset.copy()
    df["V5"] = np.nan
    result = validate_input_frame(df)
    assert not result.ok


def test_ensure_feature_order_produces_full_schema():
    df = ensure_feature_order([{"Time": 1.0, "Amount": 10.0}])
    assert list(df.columns) == NUMERIC_FEATURES
    assert df["V1"].isna().all()
    assert df.loc[0, "Amount"] == 10.0


def test_pipeline_fit_transform(small_dataset):
    pipeline = build_preprocessing_pipeline()
    X, y = split_X_y(small_dataset)
    Xt = pipeline.fit_transform(X)
    assert Xt.shape == (len(X), len(NUMERIC_FEATURES))
    # Scaler centres roughly around 0 after transform
    assert abs(np.median(Xt, axis=0)).mean() < 0.5
