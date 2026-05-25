# VocabAtlas - 3D Visualization of LLM Generation Trajectories

A KTH degree project (VT26) for visualizing LLM latent space and generation trajectories using dynamic Level-of-Detail (LOD) rendering.

## Quick Start

### Docker (Recommended)
```bash
# CPU (default)
docker compose --profile cpu up --build

# GPU (requires NVIDIA Container Toolkit)
docker compose --profile gpu up --build
```
- Frontend: http://localhost:5173
- Backend API: http://localhost:8000
- API Docs: http://localhost:8000/docs

### Running Tests
```bash
docker exec vocab-atlas-backend pytest tests/ -v
```

## Features

- **3D vocabulary space** — full model vocabulary projected into 3D via UMAP, cached to disk for instant reload
- **Generation trajectories** — token-by-token generation streamed as a live path through the vocabulary space
- **Level-of-Detail rendering** — four LOD levels based on camera distance keep large vocabularies (50k+ tokens) interactive
- **HDBSCAN clustering** — automatic semantic clustering of the vocabulary with WordNet-based annotation
- **Multiple embedding spaces** — input embeddings or last hidden states; both visualized in the same stable coordinate space
- **Pluggable projection backends** — UMAP or PCA, with configurable parameters exposed in the UI
- **Top-p/k hybrid sampling** — nucleus + top-k filtering controls which candidate tokens are shown per generation step
- **SSE streaming** — generation trajectory and model loading status streamed via Server-Sent Events

## Tech Stack

| Layer | Technology |
|-------|------------|
| **Frontend** | React 19, TypeScript, Vite, Three.js, React Three Fiber (R3F), Zustand |
| **Backend** | Python 3.11, FastAPI, scikit-learn (HDBSCAN), UMAP-learn |
| **ML Models** | HuggingFace Transformers, llama.cpp (GGUF), Mock (testing) |
| **Container** | Docker, Docker Compose (cpu / gpu profiles) |
| **Testing** | pytest (backend), vitest (frontend) |

## Project Structure

```
VocabAtlas/
├── backend/
│   ├── api/                    # FastAPI routes & Pydantic models
│   ├── core/                   # Shared constants
│   ├── services/
│   │   ├── providers/          # Model providers (huggingface, llama-cpp, mock)
│   │   ├── projection/         # Projection backends (UMAP, PCA) + registry
│   │   ├── annotation_providers/ # Token annotation (WordNet, POS, token type)
│   │   ├── vocabulary_umap.py  # Pre-fitted vocabulary UMAP service
│   │   ├── vocabulary_clustering.py # HDBSCAN cluster state
│   │   ├── clustering.py       # Clustering utilities
│   │   └── status_tracker.py   # SSE loading stage tracker
│   ├── scripts/                # Evaluation & figure generation scripts
│   ├── tests/                  # pytest test suite
│   └── main.py
├── frontend/
│   ├── src/
│   │   ├── components/         # React components (pipeline, visualization)
│   │   ├── constants/          # UI constants
│   │   ├── hooks/              # Zustand store
│   │   ├── services/           # Axios API client
│   │   ├── types/              # TypeScript types
│   │   └── utils/              # Helpers
│   └── package.json
├── docs/                       # Architecture decision records (ADRs)
├── docker-compose.yml
└── README.md
```

## API Reference

The full interactive API is available at `http://localhost:8000/docs`. Key endpoints:

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/health` | GET | Health check |
| `/api/models` | GET | Browse available models |
| `/api/providers` | GET | List registered model providers |
| `/api/projections` | GET | List projection methods with parameter schemas |
| `/api/status` | GET | Current loading stage and progress |
| `/api/status/stream` | GET | SSE stream of loading status updates |
| `/api/vocabulary/positions` | GET | Fit/load vocabulary UMAP and return 3D token positions |
| `/api/vocabulary/cluster` | GET | Run HDBSCAN on vocabulary positions |
| `/api/vocabulary/annotate` | GET | Annotate clusters (WordNet, POS, token type) |
| `/api/vocabulary/validate` | GET | Score cluster semantic coherence |
| `/api/generate` | POST | Generate text and stream trajectory steps via SSE |
| `/api/embed` | POST | Embed a single text |
| `/api/cluster` | POST | Cluster arbitrary embeddings (HDBSCAN) |
| `/api/reduce` | POST | Reduce dimensions (standalone UMAP/PCA) |

### Generation

```bash
curl -X POST "http://localhost:8000/api/generate" \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "The meaning of life is",
    "model_provider": "huggingface",
    "max_tokens": 50,
    "top_k": 10,
    "top_p": 0.9,
    "temperature": 0.7
  }'
```

Each `trajectory_step` SSE event contains:

| Field | Type | Description |
|-------|------|-------------|
| `step` | int | 0-indexed position in the sequence |
| `token.id` | int | Vocabulary ID of the selected token |
| `token.text` | string | Decoded text |
| `token.logit` | float | Temperature-scaled logit |
| `token.probability` | float | Full-vocabulary softmax probability |
| `top_k_tokens` | array | Top candidates ordered by probability |
| `entropy` | float | Shannon entropy over the full distribution |
| `position_3d` | float[3] | 3D UMAP position in vocabulary space |

Token selection is greedy — `top_k` and `top_p` control which alternatives are shown, not which token is picked.

## Model Providers

| Provider | Key | Notes |
|----------|-----|-------|
| HuggingFace Transformers | `huggingface` | Default. Supports input embeddings and last hidden states. |
| llama.cpp | `llama-cpp` | Local GGUF models. Place files in the `/models` volume. |
| Mock | `mock` | Deterministic random embeddings for testing. No model files needed. |

## Development

### Adding a New Model Provider

1. Create `backend/services/providers/my_provider.py` inheriting from `ModelProvider`
2. Set the `PROVIDER_LABEL` class attribute (display name shown in UI)
3. Implement all abstract members:
   - `load_model(model_path)` — load weights
   - `embed(text)` — single-text embedding
   - `generate(prompt, ...)` — token-by-token generation
   - `get_vocab_embeddings()` — full vocabulary embeddings
   - `get_tokenizer()` — `{token_id: token_text}` dict
   - `vocab_size` property
   - `model_name` property
   - `list_models(offset, limit, search)` classmethod
4. Register in `backend/services/providers/registry.py` under a canonical key

### Adding a New Projection Backend

1. Create `backend/services/projection/my_projection.py` inheriting from `ProjectionProvider`
2. Set `PROJECTION_LABEL` and `PARAMETER_SCHEMA`
3. Implement `fit()`, `transform()`, `load()`, `is_fitted()`, `get_positions()`
4. Register in `backend/services/projection/registry.py`

## Testing

```bash
# Run all backend tests
docker exec vocab-atlas-backend pytest tests/ -v

# Run a specific file
docker exec vocab-atlas-backend pytest tests/test_api.py -v

# Run with coverage
docker exec vocab-atlas-backend pytest tests/ --cov=services
```

## License

MIT
