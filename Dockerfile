# Build stage: dependencies from the lock file, and the embedding model downloaded once.
FROM astral/uv:0.11.7 AS uv

FROM python:3.12-slim AS build

COPY --from=uv /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=0 \
    UV_NO_DEV=1

WORKDIR /app
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --locked --no-install-project

ARG EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
RUN /app/.venv/bin/python -c \
    "from fastembed import TextEmbedding; TextEmbedding('${EMBEDDING_MODEL}', cache_dir='/opt/models')" \
    && chmod -R a+rX /opt/models


# Runtime stage: no build tools, non-root, nothing downloaded at runtime.
FROM python:3.12-slim

RUN useradd --system --uid 10001 --no-create-home app \
    && mkdir -p /var/lib/kb/audit \
    && chown app:app /var/lib/kb/audit

COPY --from=build /app/.venv /app/.venv
COPY --from=build /opt/models /opt/models
COPY app /app/app

ENV PATH=/app/.venv/bin:$PATH \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HUB_OFFLINE=1 \
    ORT_DISABLE_TELEMETRY=1 \
    FASTEMBED_CACHE_PATH=/opt/models \
    DATA_DIR=/app/data \
    AUDIT_LOG=/var/lib/kb/audit/audit.jsonl

WORKDIR /app
USER app
EXPOSE 8000

CMD ["uvicorn", "app.api:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
