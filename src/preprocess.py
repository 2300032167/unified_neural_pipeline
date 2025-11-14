"""Preprocessing pipeline: simple imputation + scaling."""
import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from typing import Tuple

def build_preprocessing_pipeline() -> Pipeline:
    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="mean")),
        ("scaler", StandardScaler())
    ])
    return pipeline

def fit_transform(pipeline: Pipeline, X: pd.DataFrame) -> Tuple:
    Xt = pipeline.fit_transform(X)
    return Xt, pipeline

def transform(pipeline: Pipeline, X: pd.DataFrame):
    return pipeline.transform(X)
