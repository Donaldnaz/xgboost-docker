FROM python:3.13-slim

WORKDIR /app

# Model files live in ./artifacts:
#   model.skops, MLmodel, python_env.yaml
# MLmodel: sklearn MLPClassifier, serialization_format skops, sklearn 1.9.1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py .
COPY artifacts/ artifacts/

EXPOSE 8080

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8080"]
