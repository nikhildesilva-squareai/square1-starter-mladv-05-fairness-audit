# Fairness Audit & Bias Mitigation for a Lending Model — Square 1 AI starter

**Part of [Square 1 AI](https://square1-tutor.vercel.app) · Advanced Machine Learning · Project 5.**

✅ **Data included.** The dataset is committed in [`dataset/`](dataset/) — the same standardized, 100% synthetic, Square 1-owned dataset every learner uses (no third-party or personal data). You can also download it as a single zip from the project page on Square 1.

🚀 **Start here.** Implement the function stubs (they `raise NotImplementedError`) until the contract tests pass, then build out the full solution described in the project brief. Nova reviews your code + git history.

MIT licensed — fork it, build on it, put it in your portfolio.

---

# Fairness Audit & Bias Mitigation for a Lending Model

## Scenario

You are an ML engineer at a financial services company. An internal audit has
flagged potential demographic bias in the company's automated loan-approval
model. Your job is to quantify the bias, apply mitigation techniques, and
document the accuracy–fairness trade-off.

The dataset contains ~5,000 historical loan applications with an abstract
demographic grouping (A / B). Group B applicants have historically been
approved at a lower rate — even after controlling for creditworthiness.

## What You Will Build

1. **Fairness metrics** — Disparate impact ratio, equalized odds difference,
   and calibration curves broken down by demographic group.
2. **Bias mitigation** — Pre-processing (sample reweighting) and
   post-processing (group-specific threshold adjustment).
3. **Trade-off analysis** — A before/after comparison showing how mitigation
   affects both accuracy and fairness.

## Deliverables

| File | Purpose |
|------|---------|
| `fairness/metrics.py` | Implement `disparate_impact_ratio`, `equalized_odds_difference`, `calibration_by_group` |
| `fairness/mitigation.py` | Implement `reweight_samples`, `threshold_adjustment`, `measure_tradeoff` |
| `run.py` | End-to-end audit pipeline (already wired — just implement the functions) |

## Quick Start

```bash
pip install -r requirements.txt
python run.py            # runs the full audit pipeline
pytest tests/            # contract tests must pass
```

## Dataset

Place `loan_applications.csv` in a `dataset/` directory alongside `starter/`,
or update the path in `run.py`.
