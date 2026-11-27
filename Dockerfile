# syntax=docker/dockerfile:1
#
# CPU image: the API + UI with pre-built indexes and the embedding model baked in, so a cold
# start is "load files", not "download 2 GB and embed 2,400 chunks".
#
#   docker build -t indic-rag .                       # bakes bge-m3 (~2.2 GB layer)
#   docker build --build-arg BAKE_MODEL=0 -t indic-rag:slim .   # model fetched on first start
#   docker run -p 8000:7860 -e LLM_API_KEY=... indic-rag
#
# Runs as uid 1000, the user Hugging Face Spaces uses. Listens on 7860 (Spaces' app_port).

ARG PYTHON=3.11-slim

# ---------------------------------------------------------------- builder
FROM python:${PYTHON} AS builder
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
# CPU-only torch first: the default wheel pulls ~2 GB of CUDA libraries nobody here uses.
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
WORKDIR /build
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install ".[ml]"

# ---------------------------------------------------------------- runtime
FROM python:${PYTHON} AS runtime
RUN useradd --create-home --uid 1000 app
COPY --from=builder /opt/venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    INDIC_RAG_DATA_DIR=/app/data \
    INDIC_RAG_MODELS_DIR=/app/models \
    INDIC_RAG_API_HOST=0.0.0.0 \
    INDIC_RAG_API_PORT=7860 \
    INDIC_RAG_LOG_JSON=true \
    HF_HOME=/app/models/hf \
    TOKENIZERS_PARALLELISM=false
WORKDIR /app
RUN mkdir -p data/traces data/cache models && chown -R app:app /app
USER app

# the data bundle: chunks + BM25 + dense index (see docs/DECISIONS.md D21); no PDFs, no OCR
COPY --chown=app:app data/manifest.json data/manifest.json
COPY --chown=app:app data/chunks data/chunks
COPY --chown=app:app data/index data/index

# Bake the embedding weights and prove they are the ones the index was built with: the build
# fails if re-embedding sample chunks does not reproduce the stored vectors.
ARG BAKE_MODEL=1
RUN if [ "$BAKE_MODEL" = "1" ]; then indic-rag verify-bundle; else indic-rag verify-bundle --no-model; fi

EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
  CMD python -c "import json,urllib.request as u; \
d=json.load(u.urlopen('http://127.0.0.1:7860/healthz', timeout=4)); \
raise SystemExit(0 if d['status'] in ('ok','loading') else 1)"
CMD ["indic-rag", "serve"]
