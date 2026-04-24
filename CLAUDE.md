# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Latent Lens is a KTH degree project (VT26) for visualizing LLM latent space and generation trajectories using 3D dynamic Level-of-Detail (LOD) rendering. It consists of a Python/FastAPI backend and a React/Three.js frontend.

## Commands

### Docker (recommended for full stack)
```bash
# Start both services
docker-compose up --build

# Run backend tests inside container
docker-compose exec backend pytest tests/ -v
```

### Backend (local)
```bash
cd backend
pip install -r requirements.txt
uvicorn main:app --reload --host 0.0.0.0 --port 8000

# Run all tests
pytest tests/ -v

# Run a single test file
pytest tests/test_api.py -v

# Run with coverage
pytest tests/ --cov=services
```

### Frontend (local)
```bash
cd frontend
npm install
npm run dev        # dev server at http://localhost:5173
npm run build      # tsc + vite build
npm run lint       # eslint
npm run test       # vitest (watch mode)
npm run test:run   # vitest (single run)
```

### Environment Variables
- `MODEL_PROVIDER`: Provider type (default: `sentence-transformers`). Options: `mock`, `huggingface`, `sentence-transformers`, `llama-cpp`
- `MODEL_PATH`: Default model path used when no model is explicitly selected in the UI
- `HF_TOKEN`: HuggingFace token for authenticated Hub requests (optional, higher rate limits)
- `LLAMA_MODEL_DIR`: Directory scanned for `.gguf` files (default: `/models`)
- `VITE_API_URL`: Backend URL for frontend (default: `http://backend:8000` in Docker)

## Architecture

### Backend (`backend/`)

**Entry point**: `main.py` — FastAPI app with CORS configured for localhost:5173/3000.

**API layer** (`api/`):
- `routes.py` — All HTTP endpoints under `/api` prefix. Manages a global `_model_registry` dict (thread-safe) that lazily loads model providers on first use.
- `models.py` — Pydantic request/response models.

**Services layer** (`services/`):
- `model_provider.py` — Abstract base class `ModelProvider` defining the contract: `embed()`, `generate()`, `get_vocab_embeddings()`, `get_tokenizer()`.
- `providers/` — Concrete implementations: `MockProvider` (testing), `HuggingFaceProvider`, `LlamaCppProvider`, `SentenceTransformerProvider`. Registered in `registry.py` via `ModelRegistry`.
- `vocabulary_umap.py` — `VocabularyUMAPService`: fits UMAP once on the full vocabulary, caches to disk, then uses `transform()` (not `fit_transform`) for trajectory tokens to maintain a stable coordinate space. This is the critical design choice for meaningful visualization.
- `dimensionality_reduction.py` — Standalone UMAP wrapper used as fallback when vocabulary UMAP is not fitted.
- `clustering.py` — HDBSCAN clustering (sklearn native, no extra deps).
- `evaluation.py` — NMI and ARI clustering evaluation metrics.
- `status_tracker.py` — Singleton tracking loading stages (`idle` → `loading_model` → `extracting_embeddings` → `fitting_umap` → `ready`). Streamed to frontend via SSE at `/api/status/stream`.

**Generation flow**: `POST /api/generate` returns SSE stream. The provider's `generate()` runs in a thread pool executor (synchronous providers), then UMAP positions are computed for all steps, then each step is streamed as `trajectory_step` events.

### Frontend (`frontend/src/`)

**State management**: Single Zustand store in `hooks/useStore.ts`. All application state lives here: embeddings, trajectory, visualization params, scene params, loading status.

**Visualization stack**: React Three Fiber (R3F) + Three.js. Main scene entry is `LatentSpaceViewer.tsx`.

**Key components**:
- `LODPointCloud.tsx` / `ChunkedLODPointCloud.tsx` — Render vocabulary tokens with Level-of-Detail based on camera distance (4 LOD levels: 0–10, 10–25, 25–50, 50+).
- `TrajectoryPath.tsx` — Renders generation trajectory as connected nodes through the vocabulary space.
- `VisualizationControls.tsx` — Sliders for nodeSize, linkThickness, textOpacity, labelFadeDistance, LOD distances.
- `ControlPanel.tsx` — Model loading UI with status polling via SSE.
- `TrajectorySidebar.tsx` — Shows per-step token info and top-k alternatives.
- `SelectionDetails.tsx` — Details for selected token/step.

**API client**: `services/api.ts` — Axios-based client. SSE connections use `EventSource` directly.

**Types**: `types/index.ts` — Shared TypeScript types matching backend Pydantic models.

## Adding a New Model Provider

1. Create `backend/services/providers/my_provider.py` inheriting from `ModelProvider`
2. Implement `load_model()`, `embed()`, `generate()`, `get_vocab_embeddings()`, `get_tokenizer()`, `vocab_size`, `model_name`
3. Set `PROVIDER_LABEL` class attribute (display name shown in UI)
4. Implement `list_models(offset, limit, search)` classmethod returning `List[ModelInfo]`
5. Register in `registry.py` `_providers` dict under a canonical key (no aliases)

## Key Design Decisions

- **Vocabulary UMAP** (ADR-008): UMAP is pre-fitted on the entire vocabulary once, then `transform()` maps new embeddings to the stable coordinate space. This makes trajectory positions meaningful relative to the vocabulary cloud. Cache stored at `~/.cache/latent_lens` (Linux) or `%LOCALAPPDATA%/latent_lens` (Windows).
- **LOD** (ADR-007): Four detail levels based on camera distance control rendering cost. Thresholds are configurable from the frontend.
- **Default provider**: `sentence-transformers` — lightweight, no GPU needed. Use `huggingface` for real logits during generation. `mock` for testing without loading any model.
- **SSE streaming**: Both generation trajectory and loading status use Server-Sent Events, not WebSockets.
- **HDBSCAN clustering** (ADR-010, supersedes ADR-002): `sklearn.cluster.HDBSCAN` (available since sklearn 1.3). No extra deps. Use `min_cluster_size` (not `eps`). New points are assigned via nearest-centroid prediction with a distance threshold. `store_centers='centroid'` exposes `centroids_` for LOD macro-nodes.
