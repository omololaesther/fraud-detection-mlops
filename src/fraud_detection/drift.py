"""Population Stability Index (PSI) based drift detector.

PSI is a standard, interpretable drift metric used widely in credit-risk and
fraud models. Rule of thumb (industry-standard thresholds):
  PSI <  0.10 : no significant change
  0.10-0.25   : some drift -> warn
  PSI >= 0.25 : significant drift -> alert / retrain

We compute PSI per numeric feature and aggregate: alert fires if (a) any
single feature is above the alert threshold, or (b) the fraction of
warn-level features crosses `DRIFT_FEATURE_FRACTION_ALERT`.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .config import (
    DRIFT_FEATURE_FRACTION_ALERT,
    DRIFT_PSI_ALERT,
    DRIFT_PSI_WARN,
)
from .preprocessing import NUMERIC_FEATURES

logger = logging.getLogger(__name__)


def _psi(expected: np.ndarray, actual: np.ndarray, buckets: int = 10) -> float:
    """Classic Population Stability Index between two samples.

    We bucket by percentiles of `expected` so that drift is measured against
    the reference (training) distribution.
    """
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    expected = expected[~np.isnan(expected)]
    actual = actual[~np.isnan(actual)]
    if len(expected) == 0 or len(actual) == 0:
        return 0.0

    # Bucket edges from expected quantiles, deduplicated for near-constant features
    quantiles = np.linspace(0, 1, buckets + 1)
    edges = np.unique(np.quantile(expected, quantiles))
    if len(edges) < 3:  # Degenerate / near-constant feature
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf

    exp_counts, _ = np.histogram(expected, bins=edges)
    act_counts, _ = np.histogram(actual, bins=edges)

    # Small-sample smoothing to avoid divide-by-zero / log(0)
    eps = 1e-6
    exp_frac = exp_counts / max(len(expected), 1) + eps
    act_frac = act_counts / max(len(actual), 1) + eps

    return float(np.sum((act_frac - exp_frac) * np.log(act_frac / exp_frac)))


@dataclass
class DriftResult:
    per_feature_psi: dict[str, float]
    n_warn_features: int
    n_alert_features: int
    max_psi: float
    alert: bool
    reason: str

    def to_dict(self) -> dict:
        return asdict(self)


def detect_drift(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    features: Iterable[str] | None = None,
) -> DriftResult:
    """Compute per-feature PSI and aggregate to a single alert decision."""
    features = list(features) if features is not None else NUMERIC_FEATURES
    psi_values: dict[str, float] = {}
    for f in features:
        if f not in reference.columns or f not in current.columns:
            continue
        psi_values[f] = _psi(reference[f].values, current[f].values)

    n_warn = sum(1 for v in psi_values.values() if v >= DRIFT_PSI_WARN)
    n_alert = sum(1 for v in psi_values.values() if v >= DRIFT_PSI_ALERT)
    max_psi = max(psi_values.values(), default=0.0)

    alert = False
    reasons: list[str] = []
    if n_alert >= 1:
        alert = True
        reasons.append(f"{n_alert} feature(s) above PSI={DRIFT_PSI_ALERT}")
    warn_frac = (n_warn / max(len(psi_values), 1))
    if warn_frac >= DRIFT_FEATURE_FRACTION_ALERT:
        alert = True
        reasons.append(
            f"{warn_frac:.0%} of features at warn-level (threshold {DRIFT_FEATURE_FRACTION_ALERT:.0%})"
        )
    reason = "; ".join(reasons) if reasons else "no significant drift"

    return DriftResult(psi_values, n_warn, n_alert, max_psi, alert, reason)


def save_drift_report(result: DriftResult, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result.to_dict(), f, indent=2)
