FROM python:3.12-slim

WORKDIR /app
RUN pip install --no-cache-dir uv
COPY pyproject.toml ./
RUN uv pip install --system --no-cache -r pyproject.toml
COPY marginal ./marginal

# bundle.joblib and score_features.parquet are mounted here (see k8s/)
ENV MARGINAL_ARTIFACTS=/artifacts
EXPOSE 8000
USER 65534
# one worker per pod: prometheus_client counters are per process, the HPA scales pods
CMD ["uvicorn", "marginal.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
