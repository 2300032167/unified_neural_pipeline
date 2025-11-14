"""Simple Flask app for model inference."""
from flask import Flask, request, jsonify
from joblib import load
import numpy as np

def create_app(model_path):
    app = Flask(__name__)
    model = load(model_path)

    @app.route('/')
    def health():
        return jsonify({"status":"ok", "model": str(model)})

    @app.route('/predict', methods=['POST'])
    def predict():
        data = request.get_json(force=True)
        if data is None:
            return jsonify({"error":"no json body provided"}), 400
        features = data.get('features')
        if features is None:
            return jsonify({"error":"'features' key not found in json"}), 400
        # support single sample or batch
        arr = np.array(features)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        try:
            preds = model.predict(arr).tolist()
            probs = None
            if hasattr(model, 'predict_proba'):
                probs = model.predict_proba(arr).tolist()
            return jsonify({"predictions": preds, "probabilities": probs})
        except Exception as e:
            return jsonify({"error": str(e)}), 500

    return app

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True, help='path to model joblib file')
    parser.add_argument('--host', default='0.0.0.0')
    parser.add_argument('--port', default=5000, type=int)
    args = parser.parse_args()
    app = create_app(args.model)
    app.run(host=args.host, port=args.port)
