from __future__ import annotations
import pandas as pd
from typing import Tuple, Optional
from sklearn.model_selection import train_test_split

def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df

def train_test_split_strat(df: pd.DataFrame, target: str, test_size: float = 0.25, seed: int = 42, stratify: bool = True) -> Tuple[pd.DataFrame, pd.DataFrame]:
    y = df[target]
    return train_test_split(df, test_size=test_size, random_state=seed, stratify=y if stratify else None)
