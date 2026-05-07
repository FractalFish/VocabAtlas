# PROJECT KNOWLEDGE BASE

**Generated:** 2026-05-05
**Branch:** main

## OVERVIEW

KTH degree project (VT26) for visualizing LLM latent space and generation trajectories using 3D dynamic LOD rendering. Python/FastAPI backend + React/Three.js frontend.

## STRUCTURE
```
Latent_Lens/
├── backend/           # Python FastAPI
│   ├── api/          # Routes + models
│   ├── services/     # Business logic
│   │   └── providers/ # Model abstractions (Mock, HF, llama.cpp, ST)
│   └── tests/       # pytest suite
├── frontend/         # React + TypeScript + Vite
│   └── src/
│       ├── components/ # R3F visualizations (LOD, Trajectory, Controls)
│       ├── hooks/      # Zustand store
│       └── services/   # API client
└── docker-compose.yml # CPU/GPU profiles
```

## WHERE TO LOOK

| Task | Location | Notes |
|------|----------|-------|
| Add model provider | backend/services/providers/ | Inherit ModelProvider |
| Generation flow | backend/api/routes.py:658+ | SSE streaming |
| UMAP/vocabulary | backend/services/vocabulary_umap.py | ADR-008: stable coords |
| 3D visualization | frontend/src/components/ | R3F LOD rendering |
| State management | frontend/src/hooks/useStore.ts | Single Zustand store |

## CONVENTIONS (THIS PROJECT)

- **Python**: Pydantic models, threading locks for registry, SSE for streaming
- **TypeScript**: Strict TSC, `jsx: react-jsx`, no unused locals/params
- **API**: REST + SSE (not WebSockets), lazy model loading
- **Providers**: Abstraction via ModelProvider ABC + registry pattern
- **LOD**: 4 levels (0-10, 10-25, 25-50, 50+)

## ANTI-PATTERNS (THIS PROJECT)

- **Never commit node_modules** (currently included - fix: add to .gitignore)
- **Never block on model load** (lazy loading everywhere)
- **Never use WebSockets** (SSE only for streaming)

## COMMANDS
```bash
# Docker (recommended)
docker-compose up --build
docker-compose exec backend pytest tests/ -v

# Backend local
cd backend && uvicorn main:app --reload

# Frontend local
cd frontend && npm run dev
```

## NOTES

- Vocab UMAP cached at `%LOCALAPPDATA%/latent_lens` (Windows)
- Default provider: sentence-transformers
- Trajectory positions use vocabulary UMAP transform() if fitted
- 2 pre-existing test failures (mock provider defaults)