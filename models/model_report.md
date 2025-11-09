# Credit Risk Model Report
- Train AUC: 0.7780
- Test  AUC: 0.7965
- Test  KS : 0.4540
- Features : 7
- Calibration: isotonic

## Top features by IV

- dti: 1.4383
- income: 0.5913
- loan_amount: 0.5838
- age: 0.0145
- term_months: 0.0065
- employment_length: 0.0061
- region: 0.0039

## Operating Point (Max KS)
- Threshold (PD ≥ cut): 0.3651
- KS at threshold: 0.4517
- Confusion Matrix: TN=597, FP=208, FN=129, TP=316
- Precision: 0.6031 | Recall: 0.7101 | F1: 0.6522

## Stability
- PSI (train vs test PD): 0.0156

