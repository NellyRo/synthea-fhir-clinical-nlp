# End-to-end run: download -> parse FHIR -> NLP pipeline -> tests (CPU only)
# Override with --build-arg BASE_IMAGE=... to use a registry mirror.
ARG BASE_IMAGE=python:3.13-slim
FROM ${BASE_IMAGE}

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MPLBACKEND=Agg \
    HF_HOME=/app/data/hf_cache

WORKDIR /app
COPY requirements.txt .
# CPU-only PyTorch wheel keeps the image small (no CUDA libraries)
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0 \
    && pip install -r requirements.txt

COPY src/ src/
COPY tests/ tests/
COPY README.md .

# Keep outputs by mounting them:
#   docker run --rm -v "$PWD/reports:/app/reports" -v "$PWD/models:/app/models" synthea-fhir-nlp
CMD ["sh", "-c", "set -e; \
python src/download_data.py && \
python src/parse_fhir.py && \
python src/nlp_pipeline.py && \
python -m pytest -v"]
