# Latent_Lens - Development Status Report

**Project:** A 3D Visualization System for LLM Generation Trajectories in Latent Space  
**Students:** Ante Abdullahi, Khalil Khalil  
**Supervisor:** Zhenyu Li  
**Date:** 2026-03-26

---

## Executive Summary

The foundational infrastructure is complete and real LLM integration is working. Current state:
- Backend API (FastAPI) with GPT-2 via HuggingFace Transformers
- Frontend (React + R3F) with 3D trajectory visualization
- Generation streaming with UMAP-reduced 3D positions
- Interactive trajectory with token labels and top-k tooltips
- Docker multi-container setup with model caching

**Status:** Phase 2 in progress - Enhancing visualization meaningfulness.

---

## Requirements Review

### From Proposal & Individual Plan

| Requirement | Status | Notes |
|-------------|--------|-------|
| Backend data pipeline | ✅ Complete | FastAPI with HuggingFace provider |
| Vocabulary embeddings | ✅ Complete | Token embedding matrix extraction |
| Dimensionality reduction (UMAP) | ✅ Complete | Per-generation UMAP working |
| Clustering (HDBSCAN) | ⚠️ Modified | Used sklearn DBSCAN instead |
| 3D Frontend | ✅ Complete | React Three Fiber with LOD |
| Dynamic LOD | ✅ Complete | LODPointCloud component |
| Generation trajectory tracking | ✅ Complete | Streaming with 3D positions |
| Camera auto-centering | ✅ Complete | Focuses on trajectory bounds |
| Token labels | ✅ Complete | Persistent labels after generation |
| Top-k visualization | ✅ Complete | Click-to-show probability bars |
| Consistent vocabulary space | 🔲 Pending | Issue #8 |
| Probability visual encoding | 🔲 Pending | Issue #9 |
| Decision branching | 🔲 Pending | Issue #10 |
| NMI/ARI evaluation | 🔲 Pending | Pipeline ready, needs labels |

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

1. **GPT-2 Model Integration** - HuggingFace provider with token embeddings
2. **Generation Streaming** - SSE-based trajectory streaming to frontend
3. **UMAP Reduction** - 3D positions computed per generation
4. **Trajectory Visualization** - Connected path with node markers
5. **Camera Auto-Centering** - Focuses on trajectory bounds after generation
6. **Token Labels** - Persistent labels showing token text
7. **Top-k Tooltips** - Click node to see alternatives with probability bars
8. **LOD Point Cloud** - Efficient rendering for large point sets
9. **Docker Setup** - Multi-container with model caching volume

---

## What Needs Work

### Visualization Meaningfulness (Current Focus)

The current visualization shows WHERE tokens land but not WHY. Three enhancements planned:

1. **Consistent Vocabulary Coordinate Space** (Issue #8) - FOUNDATION
   - Pre-fit UMAP on full vocabulary (50,257 tokens)
   - Cache fitted UMAP for reuse across generations
   - Tokens always land at same position → comparable trajectories
   - Render vocabulary as background semantic landscape

2. **Probability-based Visual Encoding** (Issue #9)
   - Color gradient: green (confident) → red (uncertain)
   - Node size based on logit magnitude
   - Shows model's certainty at each step

3. **Decision Branching Visualization** (Issue #10)
   - Show top-k alternatives as branches at each step
   - Alternatives positioned at their vocabulary coordinates
   - Visualize "roads not taken"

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

1. **Merge current PR** - Camera centering, token labels, top-k tooltips
2. **Implement #8** - Vocabulary UMAP (foundation for meaningful visualization)
3. **Implement #9** - Probability encoding
4. **Implement #10** - Decision branching
5. **Begin Evaluation** - NMI/ARI metrics with semantic labels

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
