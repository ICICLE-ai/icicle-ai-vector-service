# syntax=docker/dockerfile:1
#
# Everything is configured at runtime through environment variables (see
# .env.example and docs/configuration.md); nothing deployment-specific is baked in.

# ---- Build stage ----
FROM python:3.11-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /build
COPY pyproject.toml ./
COPY src/ ./src/

# A venv at a fixed path, copied verbatim to the runtime stage so console-script
# shebangs (uvicorn) stay valid.
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
RUN pip install . && du -sh /opt/venv

# Optional: pre-download the BM25 encoder and a cross-encoder for clusters
# without internet access. Otherwise they download on first use (cache below).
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

# WEB_CONCURRENCY is read natively by uvicorn (--workers). Each worker is a
# separate process with its own models and CPU pool; size with CPU_POOL_SIZE.
ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    WEB_CONCURRENCY=2 \
    FASTEMBED_CACHE_PATH=/opt/models \
    HF_HOME=/opt/models/hf

WORKDIR /home/app
COPY src/ ./src/
USER app

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/readyz', timeout=4).status==200 else 1)"

# --no-access-log: the app writes its own access log without client IPs or raw paths.
ENTRYPOINT ["uvicorn", "src.app.main:app", "--host", "0.0.0.0", "--port", "8000", \
            "--no-access-log", "--proxy-headers", "--forwarded-allow-ips", "*", \
            "--timeout-graceful-shutdown", "20"]
