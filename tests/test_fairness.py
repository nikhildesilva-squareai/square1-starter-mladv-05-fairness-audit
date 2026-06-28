"""Contract tests for fairness metrics and mitigation functions."""

import numpy as np
import pandas as pd
import pytest

from fairness.metrics import disparate_impact_ratio
from fairness.mitigation import reweight_samples, measure_tradeoff


# ---------------------------------------------------------------------------
# Tiny hand-built dataset with obvious bias:
#   Group A: 8 of 10 approved  (80%)
#   Group B: 4 of 10 approved  (40%)
#   Expected DIR = 0.4 / 0.8 = 0.5
# ---------------------------------------------------------------------------
SENSITIVE = np.array(["A"] * 10 + ["B"] * 10)
Y_TRUE    = np.array([1, 1, 1, 1, 1, 1, 1, 1, 0, 0,   # Group A
                       1, 1, 1, 1, 0, 0, 0, 0, 0, 0])  # Group B
X_DUMMY   = np.random.default_rng(0).standard_normal((20, 3))


class TestDisparateImpact:
    def test_disparate_impact_detects_bias(self):
        """DIR on data where A=80% and B=40% should be 0.5."""
        result = disparate_impact_ratio(Y_TRUE, SENSITIVE)
        assert isinstance(result, float)
        assert result == pytest.approx(0.5, abs=1e-9)


class TestReweightSamples:
    def test_reweight_produces_valid_weights(self):
        """Weights must be same length as input and all positive."""
        weights = reweight_samples(X_DUMMY, Y_TRUE, SENSITIVE)
        assert len(weights) == len(Y_TRUE)
        assert all(w > 0 for w in weights)


class TestMeasureTradeoff:
    def test_measure_tradeoff_structure(self):
        """Return dict must contain the three required keys."""
        y_pred_orig = Y_TRUE.copy()
        y_pred_mit  = np.ones_like(Y_TRUE)  # approve everyone
        result = measure_tradeoff(Y_TRUE, y_pred_orig, y_pred_mit, SENSITIVE)
        assert isinstance(result, dict)
        for key in ("accuracy_change", "dir_change", "eod_change"):
            assert key in result, f"Missing key: {key}"
