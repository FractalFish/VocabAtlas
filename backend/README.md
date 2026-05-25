# Backend

FastAPI backend for VocabAtlas. Handles model loading, vocabulary projection, clustering, annotation, and generation streaming.

## Structure

```
backend/
├── api/
│   ├── routes.py         # All HTTP endpoints under /api
│   └── models.py         # Pydantic request/response models
├── core/
│   └── constants.py      # Shared defaults and constants
├── services/
│   ├── providers/        # Model providers (huggingface, llama-cpp, mock)
│   ├── projection/       # Projection backends (UMAP, PCA) + registry
│   ├── annotation_providers/ # Token annotation (WordNet, POS, token type)
│   ├── vocabulary_umap.py    # Pre-fitted vocabulary UMAP service
│   ├── vocabulary_clustering.py # HDBSCAN cluster state persistence
│   ├── clustering.py         # Clustering utilities
│   └── status_tracker.py     # SSE loading stage tracker
├── scripts/              # Thesis evaluation and figure generation
├── tests/                # pytest test suite
└── main.py               # Application entry point
```

## Running

Via Docker (recommended — see root README):

```bash
docker compose --profile cpu up --build
```

Locally:

```bash
pip install -r requirements.txt
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

## Environment variables

| Variable | Default | Description |
|----------|---------|-------------|
| `MODEL_PROVIDER` | `huggingface` | Default provider type |
| `MODEL_PATH` | *(empty)* | Pre-load a specific model at startup |
| `HF_TOKEN` | *(unset)* | HuggingFace token for authenticated Hub requests |
| `LLAMA_MODEL_DIR` | `/models` | Directory scanned for `.gguf` files |
| `HF_DEVICE` | `cpu` | Device for HuggingFace models (`cpu`, `cuda`, `auto`) |

Copy `backend/.env.example` to `backend/.env` and fill in any values you need.

## Tests

```bash
docker exec vocab-atlas-backend pytest tests/ -v
```
