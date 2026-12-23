"""Preprocessing used at BOTH training and serving time.

The transformer is a plain sklearn `Pipeline` so that the single joblib
artefact loaded by the API is guaranteed to apply identical preprocessing
steps to what was used during training. This avoids training/serving skew.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from .config import TARGET_COLUMN

# The feature schema: everything except the label.
NUMERIC_FEATURES: list[str] = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]


@dataclass
class DataValidationResult:
    ok: bool
    n_rows: int
    n_missing_columns: list[str]
    extra_columns: list[str]
    message: str


def validate_input_frame(df: pd.DataFrame, require_target: bool = False) -> DataValidationResult:
    """Lightweight schema validator used by the API, pipeline and tests."""
    required = set(NUMERIC_FEATURES) | ({TARGET_COLUMN} if require_target else set())
    present = set(df.columns)
    missing = sorted(required - present)
    extras = sorted(present - required - {TARGET_COLUMN})
    if missing:
        return DataValidationResult(False, len(df), missing, extras,
                                    f"Missing required columns: {missing}")
    if df.empty:
        return DataValidationResult(False, 0, [], extras, "Empty dataframe")
    if df[NUMERIC_FEATURES].isna().all().any():
        all_nan_cols = df[NUMERIC_FEATURES].columns[df[NUMERIC_FEATURES].isna().all()].tolist()
        return DataValidationResult(False, len(df), [], extras,
                                    f"Columns fully NaN: {all_nan_cols}")
    return DataValidationResult(True, len(df), [], extras, "ok")


def build_preprocessing_pipeline() -> Pipeline:
    """Return an unfitted preprocessing pipeline.

    - RobustScaler on Time and Amount (ULB V1..V28 are already PCA components
      with roughly standardised scales, but we still scale them for safety).
    - Median imputation as a safety net for API-side missing values, even
      though the training set has none.
    """
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[("num", numeric_transformer, NUMERIC_FEATURES)],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return Pipeline(steps=[("preprocess", preprocessor)])


def split_X_y(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Split a dataframe into feature matrix and label vector."""
    X = df[NUMERIC_FEATURES].copy()
    y = df[TARGET_COLUMN].astype(int).copy()
    return X, y


def ensure_feature_order(records: Iterable[dict]) -> pd.DataFrame:
    """Build a dataframe from raw JSON records in the exact training column order."""
    df = pd.DataFrame(list(records))
    for col in NUMERIC_FEATURES:
        if col not in df.columns:
            df[col] = np.nan
    return df[NUMERIC_FEATURES]
