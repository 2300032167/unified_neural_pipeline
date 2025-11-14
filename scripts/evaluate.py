#!/usr/bin/env python3
"""Evaluate saved model on a held-out synthetic set."""
import argparse
import joblib
from src.data import generate_synthetic_classification
from src.evaluate import evaluate_model

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='models/model.joblib', help='path to model artifact')
    parser.add_argument('--n-samples', type=int, default=500)
    args = parser.parse_args()

    artifact = joblib.load(args.model)
    preproc = artifact['preprocessor']
    model = artifact['model']

    X_df, y = generate_synthetic_classification(n_samples=args.n_samples, random_state=999)
    X = preproc.transform(X_df)
    results = evaluate_model(model, X, y)
    print("Evaluation results:")
    print(results)

if __name__ == '__main__':
    main()
