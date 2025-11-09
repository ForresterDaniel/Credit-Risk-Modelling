from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

def ks_statistic(y_true: np.ndarray, y_score: np.ndarray) -> float:
    # Compute KS statistic (max difference between CDFs of positives and negatives)
    order = np.argsort(y_score)
    y_true_sorted = y_true[order]
    y_score_sorted = y_score[order]
    cum_pos = np.cumsum(y_true_sorted) / y_true_sorted.sum()
    cum_neg = np.cumsum(1 - y_true_sorted) / (1 - y_true_sorted).sum()
    ks = np.max(np.abs(cum_pos - cum_neg))
    return float(ks)

def lift_table(y_true: np.ndarray, y_score: np.ndarray, n_groups: int = 10) -> pd.DataFrame:
    df = pd.DataFrame({'y_true': y_true, 'score': y_score})
    df['group'] = pd.qcut(df['score'], q=n_groups, duplicates='drop')
    # add observed=False here
    agg = df.groupby('group', observed=False).agg(total=('y_true', 'size'),
                                                  events=('y_true', 'sum'))
    agg['bad_rate'] = agg['events'] / agg['total']
    agg = agg.sort_index(ascending=False).reset_index()
    return agg

def population_stability_index(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    # PSI on model score distributions
    eps = 1e-9
    quantiles = np.linspace(0, 1, bins + 1)
    cuts = np.quantile(expected, quantiles)
    e_counts, _ = np.histogram(expected, bins=cuts)
    a_counts, _ = np.histogram(actual, bins=cuts)
    e_perc = e_counts / (e_counts.sum() + eps) + eps
    a_perc = a_counts / (a_counts.sum() + eps) + eps
    psi = np.sum((a_perc - e_perc) * np.log(a_perc / e_perc))
    return float(psi)
