"""Shared pytest fixtures."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

# Point MLflow and the prediction log at tmp locations so tests never touch
# the real artefacts.
os.environ.setdefault("MLFLOW_TRACKING_URI", f"sqlite:///{(PROJECT_ROOT / '_test_mlflow.db').as_posix()}")


@pytest.fixture(scope="session")
def small_dataset() -> pd.DataFrame:
    """A small, imbalanced dataset shaped like ULB credit-card fraud."""
    X, y = make_classification(
        n_samples=4000, n_features=29, n_informative=12, n_redundant=4,
        weights=[0.98, 0.02], flip_y=0.001, class_sep=1.4, random_state=42,
    )
    rng = np.random.default_rng(0)
    cols = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount", "Class"]
    df = pd.DataFrame(
        np.column_stack([
            np.sort(rng.integers(0, 50000, size=len(X))),
            X[:, :-1],                        # 28 V-columns
            np.abs(X[:, -1] * 20 + 30),       # Amount
            y,                                # Class
        ]),
        columns=cols,
    )
    df["Class"] = df["Class"].astype(int)
    return df


@pytest.fixture
def trained_pipeline(small_dataset):
    """Return a fitted pipeline on the small dataset."""
    from fraud_detection.preprocessing import build_preprocessing_pipeline, split_X_y
    from sklearn.linear_model import LogisticRegression

    pipeline = build_preprocessing_pipeline()
    pipeline.steps.append(("classifier", LogisticRegression(
        max_iter=500, class_weight="balanced", random_state=42,
    )))
    X, y = split_X_y(small_dataset)
    pipeline.fit(X, y)
    return pipeline
