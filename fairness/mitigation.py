"""Bias mitigation techniques: pre-processing and post-processing."""

import numpy as np


def reweight_samples(X, y, sensitive_attr):
    """Pre-processing: compute sample weights to balance outcomes across groups.

    Assigns higher weight to under-represented (group, outcome) combinations
    so that a weighted classifier sees equal outcome rates across groups.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        Feature matrix (not modified, but passed for interface consistency).
    y : array-like of int
        Binary labels (0 or 1).
    sensitive_attr : array-like of str
        Group labels.

    Returns
    -------
    np.ndarray of shape (n_samples,)
        Per-sample weights (all positive).
    """
    raise NotImplementedError("Implement reweight_samples")


def threshold_adjustment(y_prob, sensitive_attr, target_metric="demographic_parity"):
    """Post-processing: find group-specific thresholds that equalize the target metric.

    Instead of a single 0.5 threshold, find per-group thresholds so that
    the positive-prediction rate (demographic parity) or another metric is
    equalized across groups.

    Parameters
    ----------
    y_prob : array-like of float
        Predicted probabilities (0 to 1).
    sensitive_attr : array-like of str
        Group labels.
    target_metric : str, default 'demographic_parity'
        The fairness criterion to equalize. Currently only
        'demographic_parity' is required.

    Returns
    -------
    dict
        Mapping group_label -> optimal threshold (float).
    """
    raise NotImplementedError("Implement threshold_adjustment")


def measure_tradeoff(y_true, y_pred_original, y_pred_mitigated, sensitive_attr):
    """Compare accuracy vs fairness before and after mitigation.

    Parameters
    ----------
    y_true : array-like of int
        Ground-truth labels.
    y_pred_original : array-like of int
        Predictions from the original (biased) model.
    y_pred_mitigated : array-like of int
        Predictions after bias mitigation.
    sensitive_attr : array-like of str
        Group labels.

    Returns
    -------
    dict
        Keys:
        - 'accuracy_change': float (mitigated - original accuracy)
        - 'dir_change': float (mitigated - original disparate impact ratio)
        - 'eod_change': float (mitigated - original max equalized-odds diff)
    """
    raise NotImplementedError("Implement measure_tradeoff")
