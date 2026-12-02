# Flockform crawler worker image. Build context is the repository root:
#   docker build -f deploy/Dockerfile -t flockform-crawler:local .
# base: the crawler installed with pinned dependencies, running as an unprivileged user.
FROM python:3.12-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 libgomp1 ca-certificates && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml README.md /app/
COPY flockform /app/flockform/
COPY deploy/install.py deploy/constraints.txt /app/deploy/
ARG PYTORCH_INDEX=https://download.pytorch.org/whl/cpu
RUN PYTORCH_INDEX=${PYTORCH_INDEX} python /app/deploy/install.py
RUN useradd --create-home --uid 10001 worker && mkdir /models && chown worker:worker /models
USER worker
ENV HF_HOME=/models
ENTRYPOINT ["flockform-crawl"]
CMD ["--help"]

# tests: base plus pytest and the test suite (used by deploy/compose.test.yaml).
FROM base AS tests
USER root
RUN pip install pytest httpx textual
COPY tests /app/tests/
COPY areas /app/areas/
USER worker
ENTRYPOINT ["python","-m","pytest"]
CMD ["-q","-p","no:cacheprovider","tests/crawler"]

# production: the default target; identical to base.
FROM base AS production
# PostgreSQL is EXTERNAL and must survive destruction of this host.
