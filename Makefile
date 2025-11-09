.PHONY: venv install lint train evaluate score

venv:
	python -m venv .venv && . .venv/bin/activate || . .venv/Scripts/activate

install:
	pip install -U pip && pip install -r requirements.txt

train:
	python scripts/train.py --input data/synthetic_loans.csv --target defaulted --model-out models/logreg.pkl --config src/credit_risk/default_config.yaml

evaluate:
	python scripts/evaluate.py --input data/synthetic_loans.csv --target defaulted --model models/logreg.pkl

score:
	python scripts/score.py --input data/synthetic_loans.csv --model models/logreg.pkl --out data/scored.csv
