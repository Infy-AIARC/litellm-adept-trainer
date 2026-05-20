FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Python + build deps (gcc/libpq-dev for psycopg2 and bitsandbytes)
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.11 python3.11-dev python3-pip \
        gcc libpq-dev \
    && ln -sf /usr/bin/python3.11 /usr/local/bin/python \
    && ln -sf /usr/bin/python3.11 /usr/local/bin/python3 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN python -m pip install --no-cache-dir --upgrade pip \
 && python -m pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/

# ADAPTER_DIR must be mounted as a volume shared with the vLLM process.
# Default matches the config default; override via env var.
ENV ADAPTER_DIR=/adapters
RUN mkdir -p /adapters

# The CMD is overridden per service in docker-compose:
#   trainer-api:    uvicorn src.main:app
#   trainer-worker: celery -A src.celery_app.celery_app worker
CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "9000"]
