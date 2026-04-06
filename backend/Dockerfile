# syntax=docker/dockerfile:1
FROM python:3.11-slim

WORKDIR /app

# Ensure Numba uses thread-safe TBB backend to prevent workqueue crashes during async UMAP requests
ENV NUMBA_THREADING_LAYER=tbb

# Install system dependencies
RUN apt-get update && apt-get install -y \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install uv for blazing fast python package management
RUN pip install --no-cache-dir uv

# Copy requirements and install Python dependencies
COPY requirements.txt .
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --link-mode=copy --system -r requirements.txt

# Copy application code
COPY . .

# Expose port
EXPOSE 8000

# Run the application
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--reload"]