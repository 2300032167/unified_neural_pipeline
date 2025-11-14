FROM python:3.10-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
EXPOSE 5000
CMD ["gunicorn", "src.serve:create_app('models/model.joblib')", "-b", "0.0.0.0:5000", "--workers", "1"]
