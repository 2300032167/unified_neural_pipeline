"""Evaluation utilities."""
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pandas as pd
import numpy as np

def evaluate_model(model, X, y):
    preds = model.predict(X)
    acc = accuracy_score(y, preds)
    report = classification_report(y, preds, output_dict=False)
    cm = confusion_matrix(y, preds)
    return {"accuracy": acc, "report": report, "confusion_matrix": cm.tolist()}
