#!/usr/bin/env python3
from src.serve import create_app
import argparse
import joblib
import os
import numpy as np
from flask import Flask, request, jsonify

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='models/model.joblib', help='path to model artifact')
    parser.add_argument('--host', default='0.0.0.0')
    parser.add_argument('--port', default=5000, type=int)
    args = parser.parse_args()

    # Load the saved artifact
    artifact = joblib.load(args.model)
    preproc = artifact['preprocessor']
    model = artifact['model']

    # Create a simple Flask app that applies preproc + model
    app = Flask(__name__)

    @app.route("/")
    def health():
        return jsonify({"status": "ok"})

    @app.route("/predict", methods=["POST"])
    def predict():
        data = request.get_json(force=True)
        features = data.get("features")
        if features is None:
            return jsonify({"error": "Missing 'features'"}), 400

        arr = np.array(features)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)

        Xt = preproc.transform(arr)
        preds = model.predict(Xt).tolist()

        probs = None
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(Xt).tolist()

        return jsonify({
            "predictions": preds,
            "probabilities": probs
        })

    app.run(host=args.host, port=args.port)

if __name__ == '__main__':
    main()
