# One image for the whole app: the API (which serves the built frontend) and the job worker.
# compose.yaml runs it as two services. Model weights are NOT in the image: they live in the
# `models` volume (see DECISIONS D44). Not for dev on macOS: containers can't use MPS (D3).

FROM node:22-bookworm-slim AS frontend
WORKDIR /src
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# Python dependencies. A separate stage because sphn (needed by demucs) has no Linux ARM wheel and
# compiles from source; the compilers stay out of the final image.
FROM python:3.12-slim-bookworm AS deps
# CPU wheels by default. For an NVIDIA GPU, compose.gpu.yaml passes a CUDA index.
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
# CMAKE_POLICY_VERSION_MINIMUM: the Opus source bundled with sphn predates CMake 3.5 policies.
ENV VIRTUAL_ENV=/opt/venv UV_NO_CACHE=1 UV_HTTP_TIMEOUT=300 CMAKE_POLICY_VERSION_MINIMUM=3.5

RUN apt-get update && apt-get install -y --no-install-recommends build-essential cmake \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /usr/local/bin/uv

WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
# Versions come from uv.lock. torch and torchaudio are installed from TORCH_INDEX instead of PyPI,
# whose Linux wheels pull in the NVIDIA libraries.
RUN uv venv /opt/venv \
    && uv export --frozen --no-emit-project --no-hashes --extra models -o /tmp/locked.txt \
    && uv pip install --index-url "$TORCH_INDEX" $(grep -E '^(torch|torchaudio)==' /tmp/locked.txt | cut -d' ' -f1 | sort -u)
RUN grep -vE '^(torch|torchaudio|triton|nvidia-[a-z0-9-]+|cuda-[a-z0-9-]+)==' /tmp/locked.txt > /tmp/rest.txt \
    && uv pip install --no-deps -r /tmp/rest.txt \
    && rm /tmp/locked.txt /tmp/rest.txt

FROM python:3.12-slim-bookworm
ENV VIRTUAL_ENV=/opt/venv PATH=/opt/venv/bin:$PATH PYTHONPATH=/app/backend \
    PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*
COPY --from=deps /opt/venv /opt/venv
WORKDIR /app

COPY backend/app backend/app
COPY config.toml config.experimental.toml ./
COPY configs configs
COPY scripts/fetch_models.py scripts/
COPY --from=frontend /src/dist frontend/dist

# Named volumes copy this ownership when first created.
RUN useradd --create-home --uid 1000 app \
    && mkdir -p data models \
    && chown app:app data models
USER app

EXPOSE 8000
CMD ["python", "-m", "app.cli", "serve", "--host", "0.0.0.0"]
