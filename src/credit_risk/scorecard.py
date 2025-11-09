from __future__ import annotations
import numpy as np
import pandas as pd

def to_score(prob: np.ndarray, pdo: float = 20, base_odds: float = 50, base_score: float = 600) -> np.ndarray:
    """Convert probability to score using logistic scale.
    score = base_score - factor * ln(odds/base_odds)
    where factor = pdo / ln(2)
    """
    odds = (1 - prob) / np.clip(prob, 1e-12, 1-1e-12)
    factor = pdo / np.log(2)
    score = base_score - factor * (np.log(odds) - np.log(base_odds))
    return score

class ProbabilityToScore:
    def __init__(self, pdo=20, base_odds=50, base_score=600):
        self.pdo = pdo
        self.base_odds = base_odds
        self.base_score = base_score

    def __call__(self, prob: np.ndarray) -> np.ndarray:
        return to_score(prob, self.pdo, self.base_odds, self.base_score)
