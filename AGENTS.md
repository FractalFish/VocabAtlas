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

### Pluggable backends — mandatory registry pattern

Any capability that may have multiple interchangeable implementations (annotation backends, evaluation backends, model providers, etc.) **must** follow the same pattern as `services/providers/registry.py`:

1. **ABC** in `services/<capability>/base.py` — define the contract as abstract methods; add a `<CAPABILITY>_LABEL` class attribute for display.
2. **Concrete providers** in `services/<capability>/<name>.py` — one file per implementation.
3. **Registry class** in `services/<capability>/registry.py` — `_providers` dict (canonical name → class), `create(key)` factory, `list_<capability>s()` classmethod.
4. **Endpoint** exposes the key as a query parameter (e.g. `?annotator=wordnet`) so callers can swap providers without code changes.
5. **Mock provider** in `services/<capability>/mock.py` — deterministic output, no external deps, used in pytest.

Violating this pattern (e.g. inlining provider logic directly in a route handler) is a bug. When in doubt, copy `services/providers/registry.py` as the canonical reference.

## DEVELOPMENT WORKFLOW

### Testing — mandatory for every branch

Every feature or behaviour added in a branch **must** ship with corresponding tests:

- **Frontend store/utils** — vitest in `frontend/src/hooks/useStore.test.ts` (or sibling files). Cover: initial state of new fields, setter behaviour, any cascade side-effects (e.g. `setClusterResult` clearing downstream state).
- **Backend endpoints/services** — pytest in `backend/tests/`. Cover: happy path, error handling, and any edge cases that depend on injected state.

Run via Docker before committing:
```bash
docker exec latent-lens-frontend npx vitest run
docker exec latent-lens-backend pytest tests/ -v
```

No test → no merge.

### Status bar — mandatory enrichment

Every feature that introduces a new loading stage, background operation, or persistent session state **must** update the status bar in `App.tsx:getStatusDisplay()` so the user can see what is happening in real time.

- **Loading operations** (model load, UMAP fit, clustering, annotation) → represent as an active `stage` via `StatusTracker` (backend) or a local `loading` flag (frontend); never leave the bar unchanged while work is in progress.
- **Persistent session state** (model loaded, vocab size, cluster count, trajectory length) → surface in `buildContextText()` inside `getStatusDisplay()` so the bar always reflects current app state.
- If the backend adds a new stage to `StatusTracker`, the frontend `getStatusDisplay()` must handle it (with a human-readable message); a stage that falls through to a blank label is a bug.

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

## USER PREFERENCES (Atlas Memory)

### Git Workflow
- **Merge strategy**: Always use `git merge` (never rebase)
- **Before merging PR**: Always merge latest `main` into feature branch first — branch must not lag behind main
- **Merge commit style**: Use "Create a merge commit" on GitHub (not squash, not rebase)
- **Branch naming**: `feature/<issue-number>-<description>`
- **No direct commits to main**: All work on feature branches

### Project Workflow
- Continue working via GitHub issues (assigned to user)
- Create branch per issue or related group
- Momus review for plans if requested
- Trial-and-error acceptable for minor QA syntax issues
- DRY code, sanity checks, scientific correctness required

## NOTES

- Vocab UMAP cached at `%LOCALAPPDATA%/latent_lens` (Windows)
- Default provider: sentence-transformers
- Trajectory positions use vocabulary UMAP transform() if fitted
- 2 pre-existing test failures (mock provider defaults)