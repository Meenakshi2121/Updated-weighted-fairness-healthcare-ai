# Weighted Fairness Healthcare AI

Supplementary code and generated outputs for a context-aware weighted fairness framework for healthcare AI.

## Purpose

This repository supports a diabetes readmission fairness audit using the public Diabetes 130-US Hospitals dataset.

The audit calculates subgroup false negative rate (FNR) and false positive rate (FPR) disparities for African American and Caucasian patients, then reports weighted fairness scores under scenario-based weighting schemes.

## Important methodological note

The diabetes readmission audit uses scenario-based sensitivity weights only. Maternal mortality-derived contextual harm weights are not used in the diabetes calculation.

The maternal mortality analysis and diabetes readmission audit serve different roles in the paper:

- The maternal mortality example illustrates how public outcome data can inform a context-specific harm weight.
- The diabetes readmission audit applies the weighted fairness framework to real model outputs using scenario-based sensitivity analysis.

This avoids transferring weights across different clinical tasks.

## Files

- `run_fairness_audit.py`  
  Fetches the public UCI Diabetes 130-US Hospitals dataset, trains a baseline logistic regression model, and exports fairness audit results.

- `overall_model_performance.csv`  
  Overall model performance at the main threshold of 0.50.

- `subgroup_fnr_fpr_results.csv`  
  Confusion matrix counts, FNR, and FPR by racial subgroup at threshold 0.50.

- `weighted_fairness_scores.csv`  
  Weighted fairness scores for the diabetes readmission audit using scenario-based sensitivity weights only.

- `threshold_sensitivity_results.csv`  
  Weighted fairness scores across thresholds 0.30, 0.40, 0.50, and 0.60.

- `requirements.txt`  
  Python package requirements.

## Method Summary

The script:

1. Loads the public UCI Diabetes 130-US Hospitals dataset.
2. Defines 30-day readmission as the binary target.
3. Retains African American and Caucasian patients for subgroup audit.
4. Removes race from model training but retains it for subgroup evaluation.
5. Removes non-clinical identifier columns: `encounter_id` and `patient_nbr`.
6. Uses `patient_nbr` only for patient-level grouped train-test splitting.
7. Trains a baseline logistic regression model.
8. Calculates subgroup FNR and FPR.
9. Calculates weighted fairness scores using scenario-based diabetes audit weights.

## Weighting Schemes Used In The Diabetes Audit

| Weighting approach | w_FNR | w_FPR |
|---|---:|---:|
| Equal weighting | 0.50 | 0.50 |
| Moderate missed-readmission priority | 0.60 | 0.40 |
| Strong missed-readmission priority | 0.75 | 0.25 |
| Very strong missed-readmission priority | 0.90 | 0.10 |

No maternal mortality-derived weight is used in the diabetes audit.

## Reproduce Results

Create and activate a virtual environment, then install dependencies:

```bash
pip install -r requirements.txt
```

Run:

```bash
python run_fairness_audit.py
```

The script will generate:

- `overall_model_performance.csv`
- `subgroup_fnr_fpr_results.csv`
- `weighted_fairness_scores.csv`
- `threshold_sensitivity_results.csv`

## Notes

This code is intended as a reproducible audit demonstration, not as a deployable clinical prediction system.

Weighted fairness scores should not be interpreted as pass/fail fairness certificates. They are comparative audit scores whose interpretation depends on clinical context, subgroup sample size, model performance, threshold choice, and governance standards.
