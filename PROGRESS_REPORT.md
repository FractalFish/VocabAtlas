# Latent_Lens - Development Status Report

**Project:** A 3D Visualization System for LLM Generation Trajectories in Latent Space  
**Students:** Ante Abdullahi, Khalil Khalil  
**Supervisor:** Zhenyu Li  
**Date:** 2026-03-25

---

## Executive Summary

The foundational infrastructure is complete. A working full-stack prototype has been built with:
- Backend API (FastAPI) with model abstraction layer
- Frontend (React + R3F) with 3D visualization
- Docker multi-container setup
- 24 passing tests (1 skipped)

**Status:** Ready for Phase 2 - Real LLM integration and evaluation.

---

## Requirements Review

### From Proposal & Individual Plan

| Requirement | Status | Notes |
|-------------|--------|-------|
| Backend data pipeline | ✅ Complete | FastAPI with mock provider working |
| Vocabulary embeddings | ✅ Complete | Model abstraction supports embeddings |
| Dimensionality reduction (UMAP) | ✅ Complete | sklearn-based UMAP implemented |
| Clustering (HDBSCAN) | ⚠️ Modified | Used sklearn DBSCAN instead (compilation issues) |
| 3D Frontend | ✅ Complete | React Three Fiber with LOD-ready architecture |
| Dynamic LOD | 🔲 Pending | Architecture ready, not yet implemented |
| Generation trajectory tracking | 🔲 Pending | Need real model integration |
| NMI/ARI evaluation | 🔲 Pending | Pipeline ready, needs real data |
| Pre-Study Report | 🔲 Pending | Literature review needed |

### Tech Stack (As Proposed)

| Proposed | Implemented | Notes |
|----------|--------------|-------|
| TypeScript, React | ✅ | React 18, Vite |
| React Three Fiber | ✅ | R3F + drei helpers |
| Python, FastAPI | ✅ | FastAPI 0.109 |
| Hugging Face Transformers | ✅ (lazy) | Optional dependency |
| UMAP-learn | ✅ | 0.5.5 |
| HDBSCAN | ❌ → DBSCAN | sklearn DBSCAN - works without compilation |
| llama.cpp | ✅ (lazy) | Optional dependency |

---

## Current Architecture

```
Latent_Lens/
├── backend/
│   ├── api/
│   │   ├── models.py      # Pydantic request/response models
│   │   └── routes.py      # API endpoints
│   ├── services/
│   │   ├── model_provider.py    # Abstract base class
│   │   ├── providers/
│   │   │   ├── mock.py          # ✅ Testing provider
│   │   │   ├── huggingface.py   # Lazy-loaded HF
│   │   │   ├── llama_cpp.py     # Lazy-loaded llama.cpp
│   │   │   └── registry.py      # Factory pattern
│   │   ├── clustering.py         # DBSCAN implementation
│   │   └── dimensionality_reduction.py  # UMAP wrapper
│   ├── tests/                    # 24 tests passing
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   │   ├── LatentSpaceViewer.tsx  # 3D canvas
│   │   │   └── ControlPanel.tsx       # UI controls
│   │   ├── hooks/useStore.ts          # Zustand state
│   │   ├── services/api.ts            # API client
│   │   └── types/index.ts
│   └── package.json
├── docker-compose.yml
├── docs/ADL.md
└── README.md
```

---

## What Works

1. **Mock Model Provider** - Generates random embeddings for testing
2. **Embedding API** - POST /api/embed returns vectors
3. **Clustering API** - POST /api/cluster with DBSCAN
4. **UMAP API** - POST /api/reduce to 3D
5. **Frontend 3D Viewer** - Interactive point cloud with orbit controls
6. **Docker Setup** - Multi-container with hot reload

---

## What Needs Work

### Immediate Priorities (Week 3-4)

1. **Real LLM Integration**
   - Add GPT-2 or smaller model weights
   - Test with actual embeddings
   - Verify UMAP clustering produces semantic groups

2. **Generation Trajectory**
   - Implement `/generate` endpoint
   - Extract top-k logits at each step
   - Stream trajectory to frontend

3. **LOD Architecture**
   - Design attention window mechanism
   - Implement micro-node unpacking

### Evaluation Setup (Week 5-6)

4. **NMI/ARI Metrics**
   - Prepare ground-truth labels (WordNet/BabelNet)
   - Implement evaluation script

---

## Running the Project

### Development
```bash
docker-compose up --build
# Frontend: http://localhost:5173
# API: http://localhost:8000
# API Docs: http://localhost:8000/docs
```

### Testing
```bash
docker-compose exec backend pytest tests/ -v
# Result: 24 passed, 1 skipped
```

### Switching Providers
```python
# In frontend - select provider:
- "Mock (Testing)" - works out of box
- "llama.cpp" - needs GGUF model file
- "HuggingFace" - auto-downloads on first use
```

---

## Key Decisions (ADL Summary)

1. **Multi-Provider Architecture** - Abstract ModelProvider enables easy backend swapping
2. **sklearn DBSCAN over HDBSCAN** - Avoids compilation issues in Docker
3. **Lazy Imports** - Backend starts without optional ML dependencies
4. **Zustand** - Minimal React state management
5. **UMAP for Dimensionality Reduction** - Preserves local/global structure

---

## Risks & Mitigations

| Risk | Status | Mitigation |
|------|--------|------------|
| UMAP non-determinism | ✅ Fixed | Set random_state=42 |
| Model download size | ⚠️ Pending | Use small models (GPT-2 small) |
| Cluster interpretability | 🔲 TBD | Test with real data |
| Timeline | ⚠️ 10 weeks | Core infrastructure done |

---

## Next Steps

1. **Push to GitHub** - Commit and push current state
2. **Integrate Real Model** - Add GPT-2 for actual embeddings
3. **Generate Trajectories** - Implement generation endpoint
4. **Test Visualization** - Verify semantic clustering
5. **Begin Evaluation** - NMI/ARI metrics

---

## Files Created/Modified

- `backend/api/models.py` - API schemas
- `backend/api/routes.py` - 6 endpoints
- `backend/services/model_provider.py` - Abstract interface
- `backend/services/providers/mock.py` - Test provider
- `backend/services/providers/huggingface.py` - HF implementation
- `backend/services/providers/llama_cpp.py` - llama.cpp implementation
- `backend/services/providers/registry.py` - Factory
- `backend/services/clustering.py` - DBSCAN
- `backend/services/dimensionality_reduction.py` - UMAP
- `backend/tests/` - 4 test files, 25 tests
- `frontend/src/` - Complete React app
- `docker-compose.yml` - Multi-container setup
- `README.md` - Project documentation
- `docs/ADL.md` - Architecture decisions
