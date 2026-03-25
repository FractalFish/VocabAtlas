# Architectural Decision Records (ADL)

## ADR-001: Multi-Provider Model Architecture

**Date:** 2026-03-25
**Status:** Accepted

### Context
We need to support multiple LLM backends (llama.cpp, HuggingFace transformers) while keeping the API and frontend unchanged.

### Decision
Implemented an abstract `ModelProvider` base class with provider-specific implementations:
- `services/model_provider.py` - Abstract interface
- `services/providers/llama_cpp.py` - llama.cpp implementation
- `services/providers/huggingface.py` - HuggingFace implementation
- `services/providers/mock.py` - Testing implementation
- `services/providers/registry.py` - Factory for provider creation

### Consequences
- **Positive:** Frontend and API stay unchanged when adding new models
- **Positive:** Easy to test with mock provider
- **Negative:** Requires abstract interface maintenance

---

## ADR-002: sklearn DBSCAN over HDBSCAN

**Date:** 2026-03-25
**Status:** Accepted

### Context
HDBSCAN requires complex compilation (Cython, LLVM) which fails in Docker slim images.

### Decision
Use sklearn's DBSCAN instead of hdbscan library.

### Consequences
- **Positive:** No compilation required, works out of box
- **Positive:** Fewer dependencies
- **Negative:** Slightly different clustering behavior than HDBSCAN

---

## ADR-003: Lazy Imports for Optional Dependencies

**Date:** 2026-03-25
**Status:** Accepted

### Context
torch, transformers, llama-cpp-python are large optional dependencies. Importing them at module level causes crashes when not installed.

### Decision
Use lazy imports (`try/except ImportError`) inside methods that need them, not at module level.

### Consequences
- **Positive:** Backend starts without optional dependencies
- **Positive:** Clear error messages when trying to use unavailable providers
- **Negative:** Slightly more complex code

---

## ADR-004: UMAP for Dimensionality Reduction

**Date:** 2026-03-25
**Status:** Accepted

### Context
Need to visualize high-dimensional embeddings in 3D browser view.

### Decision
Use UMAP (Uniform Manifold Approximation and Projection) for reduction to 2D/3D.

### Consequences
- **Positive:** Preserves local and global structure
- **Positive:** Fast and scalable
- **Negative:** Requires umap-learn dependency

---

## ADR-005: React Three Fiber for 3D Visualization

**Date:** 2026-03-25
**Status:** Accepted

### Context
Need interactive 3D visualization of latent space in browser.

### Decision
Use React Three Fiber (R3F) - React renderer for Three.js.

### Consequences
- **Positive:** Declarative 3D components
- **Positive:** Large ecosystem (drei helpers)
- **Negative:** Additional bundle size

---

## ADR-006: Zustand for State Management

**Date:** 2026-03-25
**Status:** Accepted

### Context
Need simple state management for embeddings, clusters, and UI state.

### Decision
Use Zustand - minimal state management for React.

### Consequences
- **Positive:** Minimal boilerplate
- **Positive:** No context provider wrapping
- **Negative:** Less structure than Redux
