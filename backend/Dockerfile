# syntax=docker/dockerfile:1
FROM python:3.11-slim

# cu121, cu124, etc. — set via docker-compose build args for GPU builds
ARG CUDA=cpu

WORKDIR /app

# Ensure Numba uses thread-safe TBB backend to prevent workqueue crashes during async UMAP requests
ENV NUMBA_THREADING_LAYER=tbb

# Install system dependencies
RUN apt-get update && apt-get install -y \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install uv for fast Python package management
RUN pip install --no-cache-dir uv

# Install PyTorch with the matching compute backend before the rest of the deps.
# sentence-transformers and transformers will then reuse the already-installed torch.
RUN --mount=type=cache,target=/root/.cache/uv \
    if [ "${CUDA}" = "cpu" ]; then \
        uv pip install --link-mode=copy --system \
            --index-url https://download.pytorch.org/whl/cpu \
            "torch>=2.0.0"; \
    else \
        uv pip install --link-mode=copy --system \
            --extra-index-url https://download.pytorch.org/whl/${CUDA} \
            "torch>=2.0.0"; \
    fi

# Install remaining dependencies
COPY requirements.txt .
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --link-mode=copy --system -r requirements.txt

# Pre-install NLTK corpora required by the WordNet annotation provider
RUN python -m nltk.downloader -d /usr/share/nltk_data wordnet omw-1.4

# Copy application code
COPY . .

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
