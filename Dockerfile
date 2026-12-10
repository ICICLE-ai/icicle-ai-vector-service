# syntax=docker/dockerfile:1
# Configured at runtime by env vars only (see .env.example).

# ---- Build stage ----
FROM python:3.11-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /build
COPY pyproject.toml ./
COPY src/ ./src/

# Fixed venv path keeps console-script shebangs valid after the copy.
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
RUN pip install . && du -sh /opt/venv

# BAKE_MODELS=1 bundles BM25 + reranker for offline clusters; else downloaded on first use.
ARG BAKE_MODELS=0
ARG BAKE_RERANK_MODEL=Xenova/ms-marco-MiniLM-L-6-v2
ENV FASTEMBED_CACHE_PATH=/opt/models
RUN mkdir -p /opt/models && if [ "$BAKE_MODELS" = "1" ]; then \
        python -c "from fastembed import SparseTextEmbedding; from fastembed.rerank.cross_encoder import TextCrossEncoder; SparseTextEmbedding('Qdrant/bm25'); TextCrossEncoder('${BAKE_RERANK_MODEL}')"; \
    fi

# ---- Runtime stage ----
FROM python:3.11-slim AS runtime

RUN groupadd --gid 1000 app && \
    useradd --uid 1000 --gid app --shell /bin/false --create-home app

COPY --from=builder /opt/venv /opt/venv
COPY --from=builder --chown=app:app /opt/models /opt/models

# uvicorn reads WEB_CONCURRENCY as --workers; each worker loads its own models.
# Native libs get 1 thread each: the app's CPU pool does the parallelism.
ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    WEB_CONCURRENCY=2 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    TOKENIZERS_PARALLELISM=false \
    FASTEMBED_CACHE_PATH=/opt/models \
    HF_HOME=/opt/models/hf

WORKDIR /home/app
COPY src/ ./src/
USER app

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/readyz', timeout=4).status==200 else 1)"

# The app writes its own access log (no IPs or raw paths).
ENTRYPOINT ["uvicorn", "src.app.main:app", "--host", "0.0.0.0", "--port", "8000", \
            "--no-access-log", "--proxy-headers", "--forwarded-allow-ips", "*", \
            "--timeout-graceful-shutdown", "20"]
