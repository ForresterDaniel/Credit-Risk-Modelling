import argparse
import pandas as pd
from sklearn.metrics import roc_auc_score, confusion_matrix, precision_recall_fscore_support
from credit_risk.metrics import ks_statistic, lift_table, population_stability_index
from joblib import load

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', required=True, help='CSV with target')
    ap.add_argument('--target', required=True)
    ap.add_argument('--model', required=True)
    ap.add_argument('--woe', required=False)
    args = ap.parse_args()

    model = load(args.model)
    # model is CreditRiskModel
    woe_path = args.woe or args.model.replace('.pkl', '.woe.pkl')
    woe = load(woe_path)

    df = pd.read_csv(args.input)
    y = df[args.target].values
    X = woe.transform(df)
    p = model.predict_proba(X)

    auc = roc_auc_score(y, p)
    ks = ks_statistic(y, p)
    lt = lift_table(y, p, 10)
    print(f"AUC: {auc:.4f}\nKS: {ks:.4f}")
    print("Lift / bad-rate by decile:")
    print(lt)

if __name__ == '__main__':
    main()
