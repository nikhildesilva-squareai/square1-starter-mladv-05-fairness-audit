# Loan Applications Dataset — Data Dictionary

## Overview

Synthetic dataset of ~5,000 historical loan applications used to train a
credit-approval model. The data contains **planted demographic bias**: Group B
applicants receive systematically lower approval rates even after controlling
for creditworthiness.

## Columns

| Column             | Type    | Description                                                        |
|--------------------|---------|--------------------------------------------------------------------|
| applicant_id       | string  | Unique identifier (APP-00001 … APP-05000)                         |
| age                | int     | Applicant age (22–65)                                              |
| income             | float   | Annual income in dollars                                           |
| debt_to_income     | float   | Debt-to-income ratio (0–0.65)                                     |
| credit_score       | int     | Credit score (300–850)                                             |
| employment_years   | float   | Years of continuous employment                                     |
| loan_amount        | float   | Requested loan amount in dollars                                   |
| demographic_group  | string  | Abstract group label: "A" (privileged) or "B" (unprivileged)      |
| approved           | int     | Historical approval decision: 1 = approved, 0 = denied            |

## Planted Bias Structure

The bias is embedded in **two layers**:

### 1. Feature-level differences (structural inequality)
- Group B has ~15% lower average income
- Group B has ~20-point lower average credit score
- Group B has higher average debt-to-income ratio
- Group B has fewer average years of employment

### 2. Decision-level bias (discriminatory pattern)
- Even controlling for the same creditworthiness (credit score, income, DTI,
  employment, loan ratio), Group B receives a **~10–12 percentage-point lower
  approval rate**.
- This creates **disparate impact** under the four-fifths rule.

## Observed Statistics

| Metric                         | Value   |
|--------------------------------|---------|
| Group A approval rate          | 51.7% |
| Group B approval rate          | 34.3% |
| Disparate impact ratio (B / A) | 0.663  |
| Four-fifths rule threshold     | 0.800   |
| Disparate impact detected      | Yes |

## Usage

This dataset is designed for a **fairness audit exercise**. Learners should:

1. Train a baseline model and measure its fairness metrics.
2. Identify the disparate impact and equalized-odds violations.
3. Apply bias-mitigation techniques (reweighting, threshold adjustment).
4. Measure the accuracy–fairness trade-off.

The demographic groups are intentionally abstract ("A" and "B") and are not
tied to any real protected class.
