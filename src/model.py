"""Model definition, training, save/load utilities."""
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from joblib import dump, load
from typing import Any, Tuple
import numpy as np

def build_model(hidden_layer_sizes=(64, 32), random_state=42, max_iter=200) -> MLPClassifier:
    model = MLPClassifier(hidden_layer_sizes=hidden_layer_sizes, max_iter=max_iter, random_state=random_state)
    return model

def train_model(model: MLPClassifier, X, y) -> MLPClassifier:
    model.fit(X, y)
    return model

def save_model(model: Any, path: str):
    dump(model, path)

def load_model(path: str):
    return load(path)
