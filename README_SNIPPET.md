# Additions: Credit Risk Modelling Toolkit

**Generated:** 2025-10-21


python .\scripts\gui_score.py


## Quick start
```bash
python -m venv .venv
# activate venv ... then
pip install -r requirements.txt

# Train (expects a CSV with binary target, e.g., 'defaulted')
python scripts/train.py --input data/synthetic_loans.csv --target defaulted --model-out models/logreg.pkl --config src/credit_risk/default_config.yaml

# Evaluate
python scripts/evaluate.py --input data/synthetic_loans.csv --target defaulted --model models/logreg.pkl

# Score new data
python scripts/score.py --input data/synthetic_loans.csv --model models/logreg.pkl --out data/scored.csv
```
## Notes
- WoE binning supports numeric and categorical columns; numeric columns receive quantile bins with optional monotonic merging.
- Model is logistic regression with optional isotonic/sigmoid calibration.
- Exposes AUC, KS, decile bad rates; PSI helper included for monitoring.
- `scorecard.to_score` converts probabilities to a 600 @ 50:1 scale (configurable).
