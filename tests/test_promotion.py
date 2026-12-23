"""Promotion-gate logic tests (pure function, no I/O)."""
from __future__ import annotations

from fraud_detection.config import PROMOTION_METRIC_DELTA, PROMOTION_MIN_PR_AUC
from fraud_detection.promotion import decide


def _meta(roc=0.95, pr=0.70, recall=0.80):
    return {"roc_auc": roc, "pr_auc": pr, "recall": recall}


def test_no_candidate_rejected():
    assert decide(None, _meta()).promoted is False


def test_first_model_auto_promoted():
    d = decide(_meta(), None)
    assert d.promoted is True
    assert "no champion" in d.reason


def test_candidate_below_min_pr_rejected():
    d = decide(_meta(pr=PROMOTION_MIN_PR_AUC - 0.05), None)
    assert d.promoted is False
    assert "PR-AUC" in d.reason


def test_candidate_must_beat_champion_by_delta():
    d = decide(_meta(pr=0.701), _meta(pr=0.700))
    # gap below threshold -> rejected
    if PROMOTION_METRIC_DELTA > 0.001:
        assert d.promoted is False


def test_strong_candidate_promoted():
    d = decide(_meta(pr=0.80), _meta(pr=0.70))
    assert d.promoted is True


def test_recall_regression_blocks_promotion():
    d = decide(_meta(pr=0.80, recall=0.5), _meta(pr=0.70, recall=0.8))
    assert d.promoted is False
    assert "recall" in d.reason
