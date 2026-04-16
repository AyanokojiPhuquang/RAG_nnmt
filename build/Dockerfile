# syntax=docker/dockerfile:1.7

FROM python:3.10-slim

# ===== ENV =====
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/opt/hf-cache \
    TRANSFORMERS_CACHE=/opt/hf-cache \
    SENTENCE_TRANSFORMERS_HOME=/opt/hf-cache \
    PYTHONPATH=/app \
    VIRTUAL_ENV=/app/.venv \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

# ===== System dependencies =====
RUN apt-get update && apt-get install -y --no-install-recommends \
    libmagic1 \
    git \
    ca-certificates \
    tini \
    curl \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# ===== Install uv =====
RUN pip install --upgrade pip setuptools wheel && \
    pip install uv

# ===== Python dependencies =====
COPY requirements.txt .

RUN uv venv && \
    uv pip install -r requirements.txt && \
    uv pip install huggingface_hub hf-transfer && \
    apt-get purge -y build-essential && \
    apt-get autoremove -y

# ===== Copy source =====
COPY source ./source
COPY storage ./storage

# ===== Expose port =====
EXPOSE 32026

# ===== Run app =====
ENTRYPOINT ["/usr/bin/tini", "--"]
CMD ["uv", "run", "python", "-m", "uvicorn", "source.main:app", "--host", "0.0.0.0", "--port", "32026"]
