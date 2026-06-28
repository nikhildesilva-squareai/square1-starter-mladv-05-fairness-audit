"""Fairness metrics for auditing model predictions across demographic groups."""

import numpy as np


def disparate_impact_ratio(y_pred, sensitive_attr):
    """Compute disparate impact ratio: P(positive|unprivileged) / P(positive|privileged).

    The four-fifths rule considers a ratio below 0.8 as evidence of
    adverse impact.

    Parameters
    ----------
    y_pred : array-like of int
        Binary predictions (0 or 1).
    sensitive_attr : array-like of str
        Group labels. The group with the *lower* positive rate is treated
        as unprivileged.

    Returns
    -------
    float
        Disparate impact ratio (0 to 1+). Values below 0.8 indicate
        potential adverse impact.
    """
    raise NotImplementedError("Implement disparate_impact_ratio")


def equalized_odds_difference(y_true, y_pred, sensitive_attr):
    """Compute max difference in TPR and FPR across groups.

    Equalized odds requires that TPR and FPR are equal across groups.
    This function measures the gap.

    Parameters
    ----------
    y_true : array-like of int
        Ground-truth labels (0 or 1).
    y_pred : array-like of int
        Binary predictions (0 or 1).
    sensitive_attr : array-like of str
        Group labels (exactly two unique values expected).

    Returns
    -------
    dict
        Keys: 'tpr_diff', 'fpr_diff', 'max_diff'.
    """
    raise NotImplementedError("Implement equalized_odds_difference")


def calibration_by_group(y_true, y_prob, sensitive_attr, n_bins=10):
    """Compute calibration curves per demographic group.

    For each group, bin the predicted probabilities and compute the mean
    predicted probability and mean actual outcome per bin.

    Parameters
    ----------
    y_true : array-like of int
        Ground-truth labels (0 or 1).
    y_prob : array-like of float
        Predicted probabilities (0 to 1).
    sensitive_attr : array-like of str
        Group labels.
    n_bins : int, default 10
        Number of probability bins.

    Returns
    -------
    dict
        Mapping group_label -> list of (bin_mean_predicted, bin_mean_actual)
        tuples. Bins with no samples are omitted.
    """
    raise NotImplementedError("Implement calibration_by_group")
