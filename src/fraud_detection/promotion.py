"""Promotion gate: decide whether a freshly trained candidate replaces the
currently deployed champion.

Rules (ALL must hold for promotion):
  1. Candidate meta file exists.
  2. Candidate meets minimum absolute thresholds (ROC-AUC, PR-AUC).
  3. If a champion exists, candidate beats champion on PR-AUC by at least
     `PROMOTION_METRIC_DELTA` (we prefer PR-AUC because the problem is
     highly imbalanced).
  4. Candidate's recall is not catastrophically lower than champion's
     (>=90% of champion recall).

Promotion = copy candidate.joblib -> champion.joblib (and meta).
"""
from __future__ import annotations

import argparse
import json
import logging
import shutil
from dataclasses import dataclass
from pathlib import Path

from .config import (
    CANDIDATE_META_FILE,
    CANDIDATE_MODEL_FILE,
    CHAMPION_META_FILE,
    CHAMPION_MODEL_FILE,
    PROMOTION_METRIC_DELTA,
    PROMOTION_MIN_PR_AUC,
    PROMOTION_MIN_ROC_AUC,
)

logger = logging.getLogger(__name__)


@dataclass
class PromotionDecision:
    promoted: bool
    reason: str
    candidate_metrics: dict | None = None
    champion_metrics: dict | None = None

    def to_dict(self) -> dict:
        return {
            "promoted": self.promoted,
            "reason": self.reason,
            "candidate_metrics": self.candidate_metrics,
            "champion_metrics": self.champion_metrics,
        }


def _read_meta(path: Path) -> dict | None:
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def decide(candidate_meta: dict | None, champion_meta: dict | None) -> PromotionDecision:
    if candidate_meta is None:
        return PromotionDecision(False, "no candidate meta present",
                                 candidate_meta, champion_meta)

    if candidate_meta["roc_auc"] < PROMOTION_MIN_ROC_AUC:
        return PromotionDecision(
            False,
            f"candidate ROC-AUC {candidate_meta['roc_auc']:.4f} < {PROMOTION_MIN_ROC_AUC}",
            candidate_meta, champion_meta,
        )
    if candidate_meta["pr_auc"] < PROMOTION_MIN_PR_AUC:
        return PromotionDecision(
            False,
            f"candidate PR-AUC {candidate_meta['pr_auc']:.4f} < {PROMOTION_MIN_PR_AUC}",
            candidate_meta, champion_meta,
        )

    if champion_meta is None:
        return PromotionDecision(True, "no champion yet — promoting first model",
                                 candidate_meta, champion_meta)

    pr_gap = candidate_meta["pr_auc"] - champion_meta["pr_auc"]
    if pr_gap < PROMOTION_METRIC_DELTA:
        return PromotionDecision(
            False,
            (f"candidate PR-AUC {candidate_meta['pr_auc']:.4f} does not beat champion "
             f"{champion_meta['pr_auc']:.4f} by {PROMOTION_METRIC_DELTA}"),
            candidate_meta, champion_meta,
        )

    # Recall safety: do not regress recall too far
    if candidate_meta["recall"] < 0.90 * champion_meta.get("recall", 0.0):
        return PromotionDecision(
            False,
            (f"candidate recall {candidate_meta['recall']:.4f} is <90% of champion "
             f"recall {champion_meta['recall']:.4f}"),
            candidate_meta, champion_meta,
        )

    return PromotionDecision(
        True,
        (f"PR-AUC improved by {pr_gap:.4f} and all thresholds met"),
        candidate_meta, champion_meta,
    )


def promote() -> PromotionDecision:
    candidate_meta = _read_meta(CANDIDATE_META_FILE)
    champion_meta = _read_meta(CHAMPION_META_FILE)

    decision = decide(candidate_meta, champion_meta)
    logger.info("Promotion decision: promoted=%s reason=%s", decision.promoted, decision.reason)

    if decision.promoted and CANDIDATE_MODEL_FILE.exists():
        shutil.copy2(CANDIDATE_MODEL_FILE, CHAMPION_MODEL_FILE)
        shutil.copy2(CANDIDATE_META_FILE, CHAMPION_META_FILE)
        logger.info("Promoted candidate -> champion: %s", CHAMPION_MODEL_FILE)
    return decision


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the promotion gate.")
    parser.add_argument("--out-json", default=None,
                        help="Optional path to dump the decision JSON.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    decision = promote()
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(decision.to_dict(), f, indent=2)
    print(json.dumps(decision.to_dict(), indent=2))
    return 0 if decision.promoted or decision.reason.startswith("no candidate") else 0


if __name__ == "__main__":
    raise SystemExit(main())
