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
**Status:** Superseded by ADR-010 (2026-04-20)

### Context
HDBSCAN requires complex compilation (Cython, LLVM) which fails in Docker slim images.

### Decision
Use sklearn's DBSCAN instead of hdbscan library.

### Consequences
- **Positive:** No compilation required, works out of box
- **Positive:** Fewer dependencies
- **Negative:** Slightly different clustering behavior than HDBSCAN

---

## ADR-010: Migrate from DBSCAN to sklearn Native HDBSCAN

**Date:** 2026-04-20
**Status:** Accepted
**Supersedes:** ADR-002

### Context
ADR-002 switched to DBSCAN due to compilation failures of the standalone `hdbscan` library in Docker slim images. This blocker no longer exists: `scikit-learn >= 1.3` ships `sklearn.cluster.HDBSCAN` natively, and the project is already on scikit-learn 1.8.0. Zero new dependencies.

Further, DBSCAN has structural limitations for vocabulary clustering:
- Requires manual `eps` tuning per dataset
- Cannot handle variable-density regions (dense function words vs. sparse domain terms)
- No cluster membership probabilities
- `predict()` on new points required a full refit (wrong)

### Decision
Replace `sklearn.cluster.DBSCAN` with `sklearn.cluster.HDBSCAN` in `services/clustering.py`. Key configuration:
- `store_centers='centroid'` — exposes `centroids_` for LOD macro-nodes (issue #23)
- New-point prediction uses nearest-centroid assignment with a distance threshold

### Consequences
- **Positive:** No new dependencies (sklearn 1.8.0 already installed)
- **Positive:** Automatic density-scale detection — no `eps` tuning
- **Positive:** Real per-point membership probabilities (`clusterer.probabilities_`)
- **Positive:** Deterministic new-point prediction via nearest-centroid assignment
- **Positive:** Cluster centroids available for LOD visualization
- **Negative:** Slightly different cluster assignments than DBSCAN (expected)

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

---

## ADR-007: Level-of-Detail (LOD) Architecture for Point Cloud Rendering

**Date:** 2026-03-26
**Status:** Proposed

### Context
The thesis core feature requires visualizing 50,000+ embedding points in 3D while maintaining smooth performance. Without LOD, rendering this many points degrades FPS significantly, especially on lower-end hardware.

### Decision
Implement a 4-level LOD system using `@react-three/drei`'s `<Detailed>` component with the following architecture:

**LOD Levels (distances in world units):**
- Level 0 (0-10): High detail - individual spheres with instanced rendering
- Level 1 (10-25): Medium detail - larger points with vertex colors
- Level 2 (25-50): Low detail - smaller points, reduced color precision
- Level 3 (50+): Minimal detail - tiny points, cluster centroids only

**Implementation:**
```tsx
<Detailed distances={[0, 10, 25, 50]}>
  <HighDetailPoints />     // InstancedMesh for individual spheres
  <MediumDetailPoints />   // BufferGeometry + PointsMaterial size=0.1
  <LowDetailPoints />      // BufferGeometry + PointsMaterial size=0.05
  <MinimalPoints />        // BufferGeometry + PointsMaterial size=0.02
</Detailed>
```

**Supporting components:**
- `PerformanceMonitor` from drei for adaptive quality adjustment
- `BufferGeometry` with `Float32BufferAttribute` for GPU-efficient point data
- `sizeAttenuation` enabled for distance-based point scaling

### Alternatives Considered
1. **Three.js native LOD**: More control but requires manual `useFrame` updates
2. **Octree culling**: Better for sparse data, overkill for dense clusters
3. **Progressive loading**: Good for streaming, not needed for static embeddings

### Consequences
- **Positive:** Maintains 30+ FPS with 50k points
- **Positive:** Smooth visual transitions between detail levels
- **Positive:** Uses battle-tested drei component
- **Negative:** Additional complexity in point cloud component
- **Negative:** Memory overhead for multiple geometry variants

---

## ADR-008: Pre-fitted Vocabulary UMAP for Consistent Coordinate Space

**Date:** 2026-03-26
**Status:** Proposed

### Context
Currently, UMAP is re-fit per generation on just the generated tokens (~30 tokens). This means:
- The same token lands at different 3D coordinates across sessions
- Trajectories cannot be meaningfully compared across generations
- No persistent "semantic landscape" exists

The LOD architecture (ADR-007) was designed to handle 50,000+ points efficiently, anticipating a full vocabulary visualization.

### Decision
Pre-fit UMAP on the full GPT-2 vocabulary (50,257 tokens) once, then use `transform()` for new tokens:

1. **Fit phase (once):** `umap.fit(all_vocab_embeddings)` → cache to disk
2. **Transform phase (per generation):** `umap.transform(trajectory_embeddings)`
3. **Determinism:** Use fixed `random_state=55` for reproducible layouts across runs

The fitted UMAP model will be cached using joblib and invalidated when the model changes.

### Consequences
- **Positive:** Consistent coordinate space across all generations
- **Positive:** Enables trajectory comparison across different prompts
- **Positive:** Vocabulary cloud provides semantic context (similar tokens cluster)
- **Positive:** Enables decision branching visualization (alternatives have stable positions)
- **Negative:** Initial fit is slow (~1-5 minutes for 50K points)
- **Negative:** ~600KB payload for vocabulary positions to frontend
- **Negative:** Cache invalidation complexity when switching models

### Alternatives Considered
1. **Keep per-generation fit:** Simpler, but loses cross-session comparability
2. **Fit on sample (10K tokens):** Faster, but incomplete coverage
3. **Use PCA instead of UMAP:** Faster, but worse structure preservation

---

## ADR-009: Top-p/k Hybrid Sampling for Generation

**Date:** 2026-04-02
**Status:** Accepted

### Context
The generation trajectory visualization needs to show not just the chosen token but also the alternative candidates considered at each step. Standard Top-k sampling shows a fixed number of alternatives regardless of probability distribution, while Top-p (nucleus) sampling adapts to the distribution but can show too many or too few candidates.

### Decision
Implement a hybrid Top-p/k sampling approach that:
1. First applies nucleus sampling (Top-p) to select tokens whose cumulative probability exceeds a threshold
2. Then caps the result to a maximum of k tokens for visualization consistency
3. Returns both the chosen token and the filtered alternatives with their probabilities

**Implementation:**
- `backend/services/model_provider.py`: Added `top_p` parameter to `generate()` method
- `backend/services/providers/huggingface.py`: Implements nucleus filtering with cumulative probability
- `backend/services/providers/llama_cpp.py`: Uses logprobs API with Top-p/k filtering
- `backend/api/models.py`: Added `top_p` field to generation request model

**Default Parameters:**
- `top_k`: 40 (maximum candidates to show)
- `top_p`: 0.9 (nucleus sampling threshold)

### Consequences
- **Positive:** Adaptive candidate selection based on probability distribution
- **Positive:** Consistent visualization with bounded number of alternatives
- **Positive:** Backward compatible with existing Top-k only implementations
- **Negative:** Slightly more complex filtering logic
- **Negative:** Requires careful tuning of both parameters for optimal results

### Alternatives Considered
1. **Top-k only:** Simpler but shows low-probability candidates when distribution is peaked
2. **Top-p only:** Adaptive but can show too many candidates in flat distributions
3. **Temperature scaling:** Affects distribution shape but doesn't solve candidate selection

---

## ADR-011: Generation Trajectory Response Format and Sampling Methodology

**Date:** 2026-05-05
**Status:** Accepted

### Context

The `/api/generate` endpoint streams `TrajectoryStep` events that each contain a
selected token, its top-k alternatives, a 3D position, and an entropy value.
Multiple questions arose about the exact meaning of each field:

- Which logit value is reported — raw (pre-temperature) or scaled?
- Are reported probabilities from the full distribution or re-normalised after filtering?
- How is entropy computed — on the filtered set or the full vocabulary?
- Is token selection random (stochastic sampling) or greedy?
- What exactly does `top_k_tokens` contain?

### Decision

The **HuggingFace provider** follows this fixed pipeline for every generation step:

```
Step 1 – Raw logits      model output at last token position
Step 2 – Temperature     logits = logits / temperature
Step 3 – Full softmax    full_probs = softmax(logits)   [vocabulary-wide]
Step 4 – Entropy         H = -Σ p·log(p)  on full_probs
Step 5 – Top-p nucleus   keep smallest prefix with cumulative prob ≥ top_p
Step 6 – Top-k cap       selection_size = min(top_k, nucleus_size)
Step 7 – Greedy select   next_token = selected_indices[0, 0]  (always deterministic)
```

**Field definitions (TrajectoryStep / TokenInfoModel):**

| Field | Source step | Meaning |
|-------|-------------|---------|
| `token.logit` | Step 2 | Temperature-scaled logit; equals raw logit only when `temperature=1.0` |
| `token.probability` | Step 3 | Full-vocabulary softmax probability; NOT re-normalised after filtering |
| `top_k_tokens` | Steps 5–6 | `min(top_k, nucleus_size)` candidates, ordered by probability (descending); same logit/probability convention as `token` |
| `entropy` | Step 4 | Shannon entropy on the *full* vocabulary distribution (before any filtering) |
| `position_3d` | Post-gen | UMAP `transform()` on the token embedding; stable across sessions (ADR-008) |

**Token selection is greedy (deterministic).** The model always picks the
highest-probability token surviving the top-p/k filter.  `top_k` and `top_p`
only affect which *alternatives* are displayed, not which token is selected.

**Provider behaviour summary:**

| Provider | Logits | Probabilities | Entropy | Notes |
|----------|--------|---------------|---------|-------|
| `huggingface` | Real (step 2) | Real (step 3) | Real (step 4) | Full pipeline |
| `llama-cpp` | Placeholder `0.0` | Placeholder `1/k` | `None` | See ADR-009 |
| `mock` | Random | Random | Random | Testing only |

### Consequences

- **Positive:** Field semantics are unambiguous and documented in one place
- **Positive:** Consistent with nucleus-sampling literature (Holtzman et al. 2020)
- **Positive:** Greedy selection avoids randomness, making trajectories reproducible
- **Negative:** Reported probabilities do not sum to 1.0 over `top_k_tokens` (they
  are slices of the full distribution); callers must not treat them as a proper
  conditional distribution over the displayed candidates
- **Negative:** `logit` is temperature-scaled, not raw; callers who want pre-temperature
  logits must divide by `temperature` themselves
