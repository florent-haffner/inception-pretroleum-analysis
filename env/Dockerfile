# syntax=docker/dockerfile:1
# Build from the repository root:  docker build -f env/Dockerfile -t inception-petroleum-analysis .
FROM python:3.13-slim-trixie

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg \
    TF_CPP_MIN_LOG_LEVEL=2 \
    MPLCONFIGDIR=/tmp/matplotlib \
    KERAS_HOME=/tmp/.keras

WORKDIR /app

# Install dependencies first to benefit from layer caching: exact versions from uv.lock, into /app/.venv
COPY --from=ghcr.io/astral-sh/uv:0.13.10 /uv /usr/local/bin/uv
ENV UV_NO_CACHE=1 \
    UV_PYTHON_DOWNLOADS=never \
    PATH="/app/.venv/bin:$PATH"
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --locked --no-dev

# Run as an unprivileged user
RUN useradd --create-home --uid 1000 app && mkdir -p /app/model && chmod 777 /app/model

# Only copy what the Python pipeline needs
COPY --chown=app:app src/ src/
COPY --chown=app:app scripts/ scripts/
COPY --chown=app:app data/ data/

USER app

# Trained weights are written here; mount a volume to keep them
VOLUME ["/app/model"]

CMD ["python", "-m", "scripts.models-calibration"]
