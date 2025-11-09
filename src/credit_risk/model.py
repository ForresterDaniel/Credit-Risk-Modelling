from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import roc_auc_score
import joblib

@dataclass
class CreditRiskModel:
    class_weight: str = 'balanced'
    C: float = 1.0
    max_iter: int = 200
    calibration: str = 'isotonic'  # 'none' | 'isotonic' | 'sigmoid'

    def __post_init__(self):
        self.base = LogisticRegression(
            class_weight=self.class_weight,
            C=self.C,
            max_iter=self.max_iter,
            solver='liblinear'
        )
        self.model = None

    def fit(self, X: pd.DataFrame, y: np.ndarray):
        if self.calibration == 'none':
            self.model = self.base.fit(X, y)
        else:
            method = 'isotonic' if self.calibration == 'isotonic' else 'sigmoid'
            self.model = CalibratedClassifierCV(self.base, method=method, cv=5).fit(X, y)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(X)[:, 1]

    def save(self, path: str):
        joblib.dump(self, path)

    @staticmethod
    def load(path: str) -> 'CreditRiskModel':
        return joblib.load(path)
