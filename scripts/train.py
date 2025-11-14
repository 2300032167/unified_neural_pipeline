#!/usr/bin/env python3
"""Train script for the unified neural pipeline."""
import argparse
from src.data import generate_synthetic_classification
from src.preprocess import build_preprocessing_pipeline, fit_transform
from src.model import build_model, train_model, save_model
import os
import joblib

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='models/model.joblib', help='output path for trained model')
    parser.add_argument('--n-samples', type=int, default=2000)
    parser.add_argument('--n-features', type=int, default=20)
    parser.add_argument('--epochs', type=int, default=200)
    args = parser.parse_args()

    X_df, y = generate_synthetic_classification(n_samples=args.n_samples, n_features=args.n_features, random_state=42)
    preproc = build_preprocessing_pipeline()
    X, preproc = fit_transform(preproc, X_df)

    model = build_model(max_iter=args.epochs)
    model = train_model(model, X, y)

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    # Save both preprocessing and model together as a dict
    artifact = {'preprocessor': preproc, 'model': model}
    joblib.dump(artifact, args.output)
    print(f"Saved model artifact to {args.output}")

if __name__ == '__main__':
    main()
