import argparse
import pandas as pd
from joblib import load
from pathlib import Path

from credit_risk.model import CreditRiskModel
from credit_risk.scorecard import ProbabilityToScore


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="CSV to score (no target required)")
    ap.add_argument("--model", required=True, help="Path to fitted model .pkl")
    ap.add_argument("--woe", required=False, help="Path to fitted WOE .woe.pkl (defaults to model path with .woe.pkl)")
    ap.add_argument("--out", required=True, help="Output CSV with probabilities and scores")
    ap.add_argument("--pdo", type=float, default=20.0)
    ap.add_argument("--base-score", type=float, default=600.0)
    ap.add_argument("--base-odds", type=float, default=50.0)
    ap.add_argument("--threshold", type=float, default=None,
                    help="Optional PD threshold for decisioning (>=threshold => decision=1)")
    args = ap.parse_args()

    # Load artifacts
    model = CreditRiskModel.load(args.model)
    woe_path = args.woe or args.model.replace(".pkl", ".woe.pkl")
    woe = load(woe_path)

    # Transform & predict
    df = pd.read_csv(args.input)
    X = woe.transform(df)
    X = X.fillna(0.0)  # neutral WoE for safety
    prob = model.predict_proba(X)

    # Score mapping
    scorer = ProbabilityToScore(pdo=args.pdo, base_odds=args.base_odds, base_score=args.base_score)
    score = scorer(prob)

    # Compose output
    out = df.copy()
    out["pd"] = prob
    out["score"] = score

    # Optional decisioning
    if args.threshold is not None:
        out["decision"] = (out["pd"] >= float(args.threshold)).astype(int)

    # Persist
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"Wrote: {args.out}")


if __name__ == "__main__":
    main()
