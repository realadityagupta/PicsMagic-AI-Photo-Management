# Single image used by both the "api" and "worker" services. They run the same
# code but with different start commands (see docker-compose.yml).
FROM python:3.11-slim

# System libraries needed by Pillow / InsightFace at runtime.
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        gcc \
        g++ \
        python3-dev \
        libglib2.0-0 \
        libgl1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install the CPU-only build of torch first. The default torch wheel bundles CUDA
# and is huge; we don't need the GPU version here.
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.3.1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# HF/InsightFace download their models on first use into these folders.
ENV HF_HOME=/data/.cache/huggingface
ENV INSIGHTFACE_HOME=/data/.insightface

EXPOSE 8000

# Default command runs the API. The worker service overrides this in compose.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
