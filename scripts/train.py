import argparse, yaml
import numpy as np
import pandas as pd
from pathlib import Path
from joblib import dump
from sklearn.metrics import (
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    precision_recall_fscore_support,
)

from credit_risk.data import load_data, train_test_split_strat
from credit_risk.woe import WOETransformer
from credit_risk.model import CreditRiskModel
from credit_risk.metrics import ks_statistic, population_stability_index


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', required=True, help='CSV with features + target')
    ap.add_argument('--target', required=True, help='Target column (1=bad, 0=good)')
    ap.add_argument('--model-out', required=True, help='Path to save model')
    ap.add_argument('--config', required=False, default='src/credit_risk/default_config.yaml')
    ap.add_argument('--export-woe', default='data/woe_bins.csv', help='CSV of bin stats & WoE')
    ap.add_argument('--export-report', default='models/model_report.md', help='Markdown report')
    args = ap.parse_args()

    # --- configuration ---
    cfg = yaml.safe_load(open(args.config)) if args.config else {}
    seed = cfg.get('seed', 42)
    split_cfg = cfg.get('split', {'test_size': 0.25, 'stratify': True})
    woe_cfg = cfg.get('woe', {'min_bin_size': 0.05, 'max_bins': 5, 'monotonic': True})
    model_cfg = cfg.get('model', {'class_weight': 'balanced', 'C': 1.0, 'max_iter': 200})
    calib_cfg = cfg.get('calibration', {'method': 'isotonic'})
    calib_method = calib_cfg.get('method', 'isotonic')

    # --- data load & split ---
    df = load_data(args.input)
    train_df, test_df = train_test_split_strat(
        df, target=args.target,
        test_size=split_cfg.get('test_size', 0.25),
        stratify=split_cfg.get('stratify', True),
        seed=seed
    )

    # --- WOE transformation ---
    woe = WOETransformer(
        max_bins=woe_cfg.get('max_bins', 5),
        min_bin_size=woe_cfg.get('min_bin_size', 0.05),
        monotonic=woe_cfg.get('monotonic', True)
    )

    X_train = woe.fit_transform(train_df, target=args.target)
    y_train = train_df[args.target].values
    X_test = woe.transform(test_df)
    y_test = test_df[args.target].values

    # Neutral-impute any residual NaNs
    X_train = X_train.fillna(0.0)
    X_test = X_test.fillna(0.0)

    # --- build WoE/IV table ---
    bin_rows = []

    # numeric features
    for col in woe.numeric_:
        cuts = woe.bins_[col]
        train_bins = pd.cut(train_df[col], bins=cuts, include_lowest=True)
        tmp = pd.DataFrame({'bin': train_bins, 'y': train_df[args.target]})
        agg = tmp.groupby('bin', dropna=False, observed=False)['y'].agg(['sum', 'count'])
        good = agg['count'] - agg['sum']
        bad = agg['sum']
        good_ratio = (good + 0.5) / (good.sum() + 1.0)
        bad_ratio = (bad + 0.5) / (bad.sum() + 1.0)
        w = np.log(good_ratio / bad_ratio)
        # iv = ((good_ratio - bad_ratio) * w).sum()  # total IV (not printed, we aggregate below)
        for idx, row in agg.reset_index().iterrows():
            iv_contrib = (good_ratio.iloc[idx] - bad_ratio.iloc[idx]) * w.iloc[idx]
            bin_rows.append([
                col, str(row['bin']), int(row['count']), int(row['sum']),
                float((row['sum'] / row['count']) if row['count'] else 0.0),
                float(w.iloc[idx]), float(iv_contrib)
            ])

    # categorical features
    for col in woe.categorical_:
        tmp = pd.DataFrame({'bin': train_df[col], 'y': train_df[args.target]})
        agg = tmp.groupby('bin', dropna=False, observed=False)['y'].agg(['sum', 'count'])
        good = agg['count'] - agg['sum']
        bad = agg['sum']
        good_ratio = (good + 0.5) / (good.sum() + 1.0)
        bad_ratio = (bad + 0.5) / (bad.sum() + 1.0)
        w = np.log(good_ratio / bad_ratio)
        # iv = ((good_ratio - bad_ratio) * w).sum()
        for idx, row in agg.reset_index().iterrows():
            iv_contrib = (good_ratio.iloc[idx] - bad_ratio.iloc[idx]) * w.iloc[idx]
            bin_rows.append([
                col, str(row['bin']), int(row['count']), int(row['sum']),
                float((row['sum'] / row['count']) if row['count'] else 0.0),
                float(w.iloc[idx]), float(iv_contrib)
            ])

    woe_df = pd.DataFrame(
        bin_rows,
        columns=['feature', 'bin', 'count', 'events', 'bad_rate', 'woe', 'iv_contrib']
    )
    Path(args.export_woe).parent.mkdir(parents=True, exist_ok=True)
    woe_df.to_csv(args.export_woe, index=False)
    print(f"Wrote WoE bins to {args.export_woe}")

    # --- model creation ---
    model = CreditRiskModel(
        class_weight=model_cfg.get('class_weight', 'balanced'),
        C=model_cfg.get('C', 1.0),
        max_iter=model_cfg.get('max_iter', 200),
        calibration=calib_method
    )

    model.fit(X_train, y_train)
    p_train = model.predict_proba(X_train)
    p_test = model.predict_proba(X_test)

    auc_tr = roc_auc_score(y_train, p_train)
    auc_te = roc_auc_score(y_test, p_test)
    ks_te = ks_statistic(y_test, p_test)

    # --- operating threshold by max KS ---
    fpr, tpr, thr = roc_curve(y_test, p_test)
    ks_by_thr = tpr - fpr
    best_idx = int(np.argmax(ks_by_thr))
    best_thr = float(thr[best_idx])
    best_ks = float(ks_by_thr[best_idx])
    y_hat = (p_test >= best_thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, y_hat).ravel()
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_test, y_hat, average='binary', zero_division=0
    )

    # --- PSI between train/test PD distributions ---
    psi_tt = population_stability_index(p_train, p_test, bins=10)

    # --- headline console printout ---
    print(f"AUC train: {auc_tr:.4f}")
    print(f"AUC test : {auc_te:.4f}")
    print(f"KS test  : {ks_te:.4f}")

    # --- persist artifacts ---
    dump(woe, Path(args.model_out).with_suffix('.woe.pkl'))
    model.save(args.model_out)

    # --- build report markdown ---
    # IV totals ranked
    iv_totals = (
        woe_df.groupby('feature', as_index=False)['iv_contrib']
              .sum()
              .rename(columns={'iv_contrib': 'iv_total'})
              .sort_values('iv_total', ascending=False)
    )
    iv_md_lines = ["", "## Top features by IV", ""]
    for _, r in iv_totals.head(20).iterrows():
        iv_md_lines.append(f"- {r['feature']}: {r['iv_total']:.4f}")
    iv_section = "\n".join(iv_md_lines)

    thr_md = f"""
## Operating Point (Max KS)
- Threshold (PD ≥ cut): {best_thr:.4f}
- KS at threshold: {best_ks:.4f}
- Confusion Matrix: TN={tn}, FP={fp}, FN={fn}, TP={tp}
- Precision: {prec:.4f} | Recall: {rec:.4f} | F1: {f1:.4f}
"""

    stability_md = f"""
## Stability
- PSI (train vs test PD): {psi_tt:.4f}
"""

    report = f"""# Credit Risk Model Report
- Train AUC: {auc_tr:.4f}
- Test  AUC: {auc_te:.4f}
- Test  KS : {ks_te:.4f}
- Features : {len(X_train.columns)}
- Calibration: {calib_method}
"""
    report += iv_section + "\n" + thr_md + stability_md + "\n"

    Path(args.export_report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.export_report).write_text(report, encoding='utf-8')
    print(f"Wrote report to {args.export_report}")


if __name__ == '__main__':
    main()
