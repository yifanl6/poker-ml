FROM node:22-bookworm-slim AS ui
WORKDIR /web
COPY web/package*.json ./
RUN npm ci
COPY web/index.html web/vite.config.js ./
COPY web/src/ src/
RUN npm run build

FROM python:3.11-slim-bookworm AS dependencies
ENV PIP_NO_CACHE_DIR=1
# eval7 can need a native build on Linux ARM64.
RUN if [ "$(uname -m)" = "aarch64" ]; then apt-get update && apt-get install -y --no-install-recommends build-essential; fi
COPY requirements-runtime.txt /tmp/
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
RUN pip download --only-binary=:all: --no-deps --index-url https://download.pytorch.org/whl/cpu \
        -d /tmp torch==2.16.0 && \
    pip install /tmp/torch-*.whl -r /tmp/requirements-runtime.txt && pip check

FROM python:3.11-slim-bookworm AS runtime
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
ENV PATH="/opt/venv/bin:$PATH" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 HOME=/tmp RIVERLENS_LOG_REQUESTS=1
WORKDIR /app
COPY --from=dependencies /opt/venv /opt/venv
COPY src/ src/
COPY artifacts/ artifacts/
USER 10001:10001
EXPOSE 8000
ENTRYPOINT ["python", "-m", "uvicorn", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
CMD ["src.worker:app"]

FROM runtime AS test
COPY tests/ tests/
ENTRYPOINT ["python", "-m", "unittest", "discover", "-s", "tests", "-v"]

FROM runtime AS app
COPY --from=ui /web/dist web/dist/
CMD ["src.api:app"]
