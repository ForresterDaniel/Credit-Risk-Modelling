from __future__ import annotations
import numpy as np
import pandas as pd
from typing import List, Dict, Optional, Tuple

class WOETransformer:
    """Simple WoE binning + transform for binary classification.

    - For numeric columns: quantile binning then optional monotonic merging.
    - For categorical columns: category-level WoE.
    """
    def __init__(self, max_bins: int = 5, min_bin_size: float = 0.05, monotonic: bool = True, target: str = None):
        self.max_bins = max_bins
        self.min_bin_size = min_bin_size
        self.monotonic = monotonic
        self.target = target
        self.bins_: Dict[str, np.ndarray] = {}
        self.mapping_: Dict[str, Dict] = {}
        self.numeric_: List[str] = []
        self.categorical_: List[str] = []

    def fit(self, df: pd.DataFrame, target: str) -> 'WOETransformer':
        self.target = target
        y = df[target].values
        X = df.drop(columns=[target])
        self.numeric_ = [c for c in X.columns if np.issubdtype(X[c].dtype, np.number)]
        self.categorical_ = [c for c in X.columns if c not in self.numeric_]

        # numeric
        for col in self.numeric_:
            x = X[col].values
            # initial quantile cuts
            qs = np.linspace(0, 1, self.max_bins + 1)
            cuts = np.unique(np.quantile(x[~np.isnan(x)], qs))
            cuts[0] = -np.inf; cuts[-1] = np.inf
            self.bins_[col] = cuts
            wmap = self._woe_for_binned(x, y, cuts)
            if self.monotonic:
                wmap = self._monotonic_merge(wmap)
            self.mapping_[col] = wmap

        # categorical
        for col in self.categorical_:
            wmap = self._woe_for_categorical(X[col].astype('category').values, y)
            self.mapping_[col] = wmap
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        assert self.target is not None, "Fit before transform"
        X = df.copy()
        if self.target in X.columns:
            X = X.drop(columns=[self.target])
        out = pd.DataFrame(index=X.index)

        # numeric
        for col in self.numeric_:
            cuts = self.bins_[col]
            binned = pd.cut(X[col], bins=cuts, include_lowest=True)
            # map to WoE; unseen/missing -> NaN, then fill neutral WoE=0.0
            out[col] = binned.map(self.mapping_[col]).astype(float).fillna(0.0)

        # categorical
        for col in self.categorical_:
            out[col] = X[col].map(self.mapping_[col]).astype(float).fillna(0.0)

        return out

    def _woe_from_groups(self, groups, y):
        df = pd.DataFrame({'g': groups, 'y': y})
        # add observed=False here
        agg = df.groupby('g', dropna=False, observed=False)['y'].agg(['sum', 'count'])
        good = agg['count'] - agg['sum']
        bad = agg['sum']
        good_ratio = (good + 0.5) / (good.sum() + 1.0)
        bad_ratio  = (bad + 0.5)  / (bad.sum() + 1.0)
        woe = np.log(good_ratio / bad_ratio)
        return woe.to_dict()

    def fit_transform(self, df: pd.DataFrame, target: str) -> pd.DataFrame:
        return self.fit(df, target).transform(df)

    # ---- helpers ----
    def _woe_for_binned(self, x: np.ndarray, y: np.ndarray, cuts: np.ndarray):
        bins = pd.cut(x, bins=cuts, include_lowest=True)
        return self._woe_from_groups(bins, y)

    def _woe_for_categorical(self, x: np.ndarray, y: np.ndarray):
        return self._woe_from_groups(x, y)

    def _woe_from_groups(self, groups, y):
        df = pd.DataFrame({'g': groups, 'y': y})
        agg = df.groupby('g', dropna=False, observed=False)['y'].agg(['sum', 'count'])
        good = agg['count'] - agg['sum']
        bad = agg['sum']
        good_ratio = (good + 0.5) / (good.sum() + 1.0)
        bad_ratio  = (bad + 0.5)  / (bad.sum() + 1.0)
        woe = np.log(good_ratio / bad_ratio)
        return woe.to_dict()

    def _monotonic_merge(self, wmap):
        # Greedy isotonic-like merging for numeric bins
        # Assumes keys are ordered categories (intervals)
        items = list(wmap.items())
        # convert to list of (interval, woe)
        merged = [items[0]]
        for iv, w in items[1:]:
            prev_iv, prev_w = merged[-1]
            if (w < prev_w):  # enforce non-decreasing WOE
                # merge by averaging
                merged[-1] = (prev_iv, (prev_w + w) / 2)
            else:
                merged.append((iv, w))
        return dict(merged)
