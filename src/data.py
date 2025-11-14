"""Data generation and loading utilities."""
from sklearn.datasets import make_classification
import numpy as np
import pandas as pd
from typing import Tuple

def generate_synthetic_classification(n_samples=2000, n_features=20, n_informative=10, n_classes=2, random_state=42) -> Tuple[pd.DataFrame, pd.Series]:
    X, y = make_classification(n_samples=n_samples, n_features=n_features, n_informative=n_informative,
                               n_redundant=0, n_classes=n_classes, random_state=random_state)
    columns = [f"f{i}" for i in range(X.shape[1])]
    df = pd.DataFrame(X, columns=columns)
    return df, pd.Series(y, name="target")
