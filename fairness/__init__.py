"""Fairness audit and bias mitigation toolkit."""

from fairness.metrics import (
    disparate_impact_ratio,
    equalized_odds_difference,
    calibration_by_group,
)
from fairness.mitigation import (
    reweight_samples,
    threshold_adjustment,
    measure_tradeoff,
)

__all__ = [
    "disparate_impact_ratio",
    "equalized_odds_difference",
    "calibration_by_group",
    "reweight_samples",
    "threshold_adjustment",
    "measure_tradeoff",
]
