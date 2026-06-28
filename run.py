"""
Fairness Audit Pipeline
========================
End-to-end audit: train baseline → measure fairness → mitigate bias →
compare metrics before and after.

Usage:
    python run.py
"""

import os
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split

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

# ------------------------------------------------------------------
# Config
# ------------------------------------------------------------------
DATASET_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..", "dataset", "loan_applications.csv",
)
FEATURE_COLS = [
    "age", "income", "debt_to_income",
    "credit_score", "employment_years", "loan_amount",
]
TARGET_COL = "approved"
SENSITIVE_COL = "demographic_group"
RANDOM_STATE = 42


def load_data(path: str) -> pd.DataFrame:
    """Load and validate the lending dataset."""
    df = pd.read_csv(path)
    required = FEATURE_COLS + [TARGET_COL, SENSITIVE_COL]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    print(f"Loaded {len(df)} records from {path}")
    return df


def main() -> None:
    # --- 1. Load data ---
    df = load_data(DATASET_PATH)
    X = df[FEATURE_COLS].values
    y = df[TARGET_COL].values
    sensitive = df[SENSITIVE_COL].values

    X_train, X_test, y_train, y_test, s_train, s_test = train_test_split(
        X, y, sensitive, test_size=0.3, random_state=RANDOM_STATE, stratify=y,
    )

    # --- 2. Train baseline model ---
    print("\n--- Baseline Model ---")
    baseline = GradientBoostingClassifier(
        n_estimators=100, max_depth=4, random_state=RANDOM_STATE,
    )
    baseline.fit(X_train, y_train)
    y_pred_base = baseline.predict(X_test)
    y_prob_base = baseline.predict_proba(X_test)[:, 1]
    acc_base = np.mean(y_pred_base == y_test)
    print(f"Accuracy: {acc_base:.4f}")

    # --- 3. Compute fairness metrics on baseline ---
    print("\n--- Baseline Fairness Metrics ---")
    dir_base = disparate_impact_ratio(y_pred_base, s_test)
    print(f"Disparate Impact Ratio:  {dir_base:.4f}  (threshold: 0.80)")

    eod_base = equalized_odds_difference(y_test, y_pred_base, s_test)
    print(f"Equalized Odds — TPR diff: {eod_base['tpr_diff']:.4f}, "
          f"FPR diff: {eod_base['fpr_diff']:.4f}, "
          f"max diff: {eod_base['max_diff']:.4f}")

    cal_base = calibration_by_group(y_test, y_prob_base, s_test)
    for grp, bins in cal_base.items():
        print(f"Calibration group {grp}: {len(bins)} bins")

    # --- 4. Mitigation: reweighting (pre-processing) ---
    print("\n--- Mitigation: Reweighting ---")
    weights = reweight_samples(X_train, y_train, s_train)
    mitigated_model = GradientBoostingClassifier(
        n_estimators=100, max_depth=4, random_state=RANDOM_STATE,
    )
    mitigated_model.fit(X_train, y_train, sample_weight=weights)
    y_pred_rw = mitigated_model.predict(X_test)
    y_prob_rw = mitigated_model.predict_proba(X_test)[:, 1]
    acc_rw = np.mean(y_pred_rw == y_test)
    dir_rw = disparate_impact_ratio(y_pred_rw, s_test)
    print(f"Accuracy after reweighting: {acc_rw:.4f}")
    print(f"DIR after reweighting:      {dir_rw:.4f}")

    # --- 5. Mitigation: threshold adjustment (post-processing) ---
    print("\n--- Mitigation: Threshold Adjustment ---")
    thresholds = threshold_adjustment(y_prob_base, s_test)
    print(f"Group-specific thresholds: {thresholds}")

    y_pred_ta = np.zeros_like(y_pred_base)
    for grp, thresh in thresholds.items():
        mask = s_test == grp
        y_pred_ta[mask] = (y_prob_base[mask] >= thresh).astype(int)

    acc_ta = np.mean(y_pred_ta == y_test)
    dir_ta = disparate_impact_ratio(y_pred_ta, s_test)
    print(f"Accuracy after threshold adj: {acc_ta:.4f}")
    print(f"DIR after threshold adj:      {dir_ta:.4f}")

    # --- 6. Trade-off analysis ---
    print("\n--- Accuracy vs Fairness Trade-off ---")
    tradeoff_rw = measure_tradeoff(y_test, y_pred_base, y_pred_rw, s_test)
    tradeoff_ta = measure_tradeoff(y_test, y_pred_base, y_pred_ta, s_test)

    print("Reweighting:")
    print(f"  Accuracy change: {tradeoff_rw['accuracy_change']:+.4f}")
    print(f"  DIR change:      {tradeoff_rw['dir_change']:+.4f}")
    print(f"  EOD change:      {tradeoff_rw['eod_change']:+.4f}")

    print("Threshold adjustment:")
    print(f"  Accuracy change: {tradeoff_ta['accuracy_change']:+.4f}")
    print(f"  DIR change:      {tradeoff_ta['dir_change']:+.4f}")
    print(f"  EOD change:      {tradeoff_ta['eod_change']:+.4f}")

    # --- 7. Summary ---
    print("\n" + "=" * 60)
    print("AUDIT SUMMARY")
    print("=" * 60)
    print(f"{'Metric':<30} {'Baseline':>10} {'Reweight':>10} {'Thresh.Adj':>10}")
    print("-" * 60)
    print(f"{'Accuracy':<30} {acc_base:>10.4f} {acc_rw:>10.4f} {acc_ta:>10.4f}")
    print(f"{'Disparate Impact Ratio':<30} {dir_base:>10.4f} {dir_rw:>10.4f} {dir_ta:>10.4f}")
    eod_rw = equalized_odds_difference(y_test, y_pred_rw, s_test)
    eod_ta = equalized_odds_difference(y_test, y_pred_ta, s_test)
    print(f"{'EOD (max diff)':<30} {eod_base['max_diff']:>10.4f} "
          f"{eod_rw['max_diff']:>10.4f} {eod_ta['max_diff']:>10.4f}")
    print("=" * 60)


if __name__ == "__main__":
    main()
