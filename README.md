# Unified Neural Pipeline

This repository is a **reference implementation** of a simple, end-to-end "Unified Neural Pipeline" designed for interview/assessment tasks.
It demonstrates data ingestion, preprocessing, model training, evaluation, model serialization, and a lightweight inference API.

**Contents**
- `src/` - code for data, preprocessing, modeling, evaluation, and serving.
- `scripts/` - CLI scripts for train / evaluate / serve.
- `tests/` - simple pytest tests.
- `Dockerfile` - containerization example.
- `requirements.txt` - Python dependencies.
- `notebooks/` - example notebook (optional).

This implementation uses `scikit-learn`'s `MLPClassifier` on a synthetic dataset (so it runs without external datasets).

## Quickstart (local)
1. Create a virtualenv and install dependencies:
   ```bash
   python -m venv venv
   source venv/bin/activate   # Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```
2. Train a model:
   ```bash
   python scripts/train.py --output models/model.joblib --epochs 50
   ```
3. Evaluate:
   ```bash
   python scripts/evaluate.py --model models/model.joblib
   ```
4. Serve (starts a Flask API):
   ```bash
   python scripts/serve.py --model models/model.joblib --host 0.0.0.0 --port 5000
   ```
   Then POST JSON like `{"features":[0.1, 0.2, ...]}` to `/predict`.

## Project Structure
```
unified_neural_pipeline/
├─ src/
│  ├─ data.py
│  ├─ preprocess.py
│  ├─ model.py
│  ├─ evaluate.py
│  └─ serve.py
├─ scripts/
│  ├─ train.py
│  ├─ evaluate.py
│  └─ serve.py
├─ models/            # generated after training
├─ tests/
├─ requirements.txt
├─ Dockerfile
└─ README.md
```

## Notes
- This project generates synthetic data using `sklearn.datasets.make_classification`. Replace with your dataset ingestion logic if needed.
- The MLP used here is intentionally small to keep runtime reasonable for interview machines.
- The repository is ready to be extended with logging, experiment tracking, CI, and more advanced model architectures.
