FROM python:3.12-slim
ARG MLFLOW_VERSION=3.18.0
RUN pip install --no-cache-dir "mlflow[genai]==${MLFLOW_VERSION}" "psycopg[binary]" boto3 \
 && apt-get update && apt-get install -y --no-install-recommends curl && rm -rf /var/lib/apt/lists/*
EXPOSE 5000
