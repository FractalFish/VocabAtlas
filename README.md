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
# Inside container
docker exec vocab-atlas-backend pytest tests/ -v
```

## Tech Stack

| Layer | Technology |
|-------|------------|
| **Frontend** | React 18, TypeScript, Vite, React Three Fiber (R3F), Zustand |
| **Backend** | Python 3.11, FastAPI, scikit-learn, UMAP-learn |
| **ML Models** | Mock (testing), HuggingFace Transformers, llama.cpp (optional) |
| **Container** | Docker, docker-compose |
| **Testing** | pytest |

## New Features

### Visualization Controls
Interactive controls for customizing the 3D visualization experience:
- **Node Size**: Adjust the size of token nodes in the visualization
- **Link Thickness**: Control the thickness of trajectory lines connecting tokens
- **Text Opacity**: Modify the transparency of token labels
- **Label Fade Distance**: Set how far labels remain visible before fading
- **LOD Distances**: Configure Level-of-Detail thresholds for performance optimization

### Top-p/k Hybrid Sampling
The backend now supports a hybrid sampling methodology that combines nucleus sampling (Top-p) with Top-k filtering:
- **Top-p (Nucleus Sampling)**: Selects the smallest set of tokens whose cumulative probability exceeds a threshold (default: 0.9)
- **Top-k Filtering**: Caps the number of visible candidates to maintain interpretability
- **Backward Compatible**: Existing generation endpoints support the new parameters with sensible defaults

### Keyboard Shortcuts
Quick access to visualization presets:
- **1**: Overview preset (smaller nodes, wider view)
- **2**: Detail preset (larger nodes, closer view)
- **3**: Balanced preset (default settings)

## Project Structure

```
VocabAtlas/
├── backend/
│   ├── api/           # FastAPI routes & models
│   ├── services/      # Business logic
│   │   ├── providers/    # Model abstraction (mock, HF, llama.cpp)
│   │   ├── clustering.py # HDBSCAN clustering
│   │   └── dimensionality_reduction.py # UMAP
│   ├── tests/         # pytest test suite
│   ├── main.py        # Application entry
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── components/   # React components
│   │   ├── hooks/        # Zustand store
│   │   ├── services/     # API client
│   │   └── types/       # TypeScript types
│   ├── package.json
│   └── vite.config.ts
├── docker-compose.yml
└── README.md
```

## Usage

### Visualization Controls
The visualization controls panel allows you to customize the 3D view in real-time:

1. **Access Controls**: Click the "Controls" button in the top-right corner of the visualization
2. **Adjust Parameters**: Use sliders to modify node size, link thickness, text opacity, and label fade distance
3. **LOD Settings**: Configure Level-of-Detail distances for optimal performance
4. **Presets**: Click preset buttons or use keyboard shortcuts for quick configuration
5. **Reset**: Click "Reset to Defaults" to restore original settings

### Keyboard Shortcuts
Use these shortcuts when not focused on an input field:
- **1**: Apply Overview preset (optimized for seeing the full trajectory)
- **2**: Apply Detail preset (optimized for examining individual tokens)
- **3**: Apply Balanced preset (default settings)

### Generation with Top-p/k Sampling
When generating text, you can control the sampling behavior:

```bash
# Example API call with Top-p/k parameters
curl -X POST "http://localhost:8000/api/generate" \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "The meaning of life is",
    "max_tokens": 50,
    "top_k": 40,
    "top_p": 0.9
  }'
```

**Parameters:**
- `top_k` (int, default: 10): Number of highest probability tokens to consider
- `top_p` (float, default: 0.9): Nucleus sampling threshold (0.0 to 1.0)

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/health` | GET | Health check |
| `/api/embed` | POST | Generate embedding for text |
| `/api/embed/batch` | POST | Generate embeddings for multiple texts |
| `/api/cluster` | POST | Cluster embeddings (DBSCAN) |
| `/api/reduce` | POST | Reduce dimensions (UMAP) |
| `/api/load-model` | POST | Load a model provider |
| `/api/generate` | POST | Generate text with Top-p/k sampling |

### Generation Endpoint Parameters

The `/api/generate` endpoint supports the following parameters:

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `prompt` | string | required | Input text to generate from |
| `max_tokens` | int | 50 | Maximum number of tokens to generate |
| `top_k` | int | 10 | Maximum number of candidate tokens to return per step |
| `top_p` | float | 0.9 | Nucleus sampling threshold — candidates are drawn from the smallest set of tokens whose cumulative probability ≥ top_p |
| `temperature` | float | 0.7 | Sampling temperature applied before softmax |

### Generation Response Format

Each `trajectory_step` SSE event contains a `TrajectoryStep` object:

| Field | Type | Description |
|-------|------|-------------|
| `step` | int | 0-indexed position in the generated sequence |
| `token.id` | int | Vocabulary ID of the selected token |
| `token.text` | string | Decoded text of the selected token |
| `token.logit` | float | **Temperature-scaled** logit (`raw_logit / temperature`). Equals the raw logit when `temperature=1.0`. |
| `token.probability` | float | Probability from the **full-vocabulary** softmax (before top-p/k filtering). Not re-normalised. |
| `top_k_tokens` | array | `min(top_k, nucleus_size)` candidates ordered by probability (descending). Same logit/probability conventions as `token`. |
| `entropy` | float | Shannon entropy H = −Σ p·log(p) computed on the **full** distribution before any filtering. Lower = more confident. |
| `embedding` | float[] | Token embedding vector (null if unavailable) |
| `position_3d` | float[3] | Stable 3D UMAP position in vocabulary space (null if UMAP not fitted) |

**Sampling behaviour:** Token selection is **greedy** — the highest-probability token
in the filtered set is always chosen.  `top_k` and `top_p` only affect which
*alternative candidates* (`top_k_tokens`) are shown, not which token is selected.
See `docs/ADL.md` ADR-011 for the full pipeline specification.

## Model Providers

The backend supports multiple model providers via abstraction layer:

1. **Mock** (default) - Random embeddings for testing
2. **HuggingFace** - Uses transformers library (requires `pip install transformers torch`)
3. **llama.cpp** - Local GGUF models (requires `pip install llama-cpp-python`)

## Development

### Adding New Model Provider

1. Create provider class in `backend/services/providers/`
2. Inherit from `ModelProvider` abstract base class
3. Implement required methods: `embed()`, `generate()`, `get_vocab_embeddings()`
4. Register in `registry.py`

### Adding New Features

1. Add tests in `backend/tests/`
2. Implement feature
3. Ensure tests pass
4. Update documentation

## Testing

```bash
# Run all tests
docker exec vocab-atlas-backend pytest tests/ -v

# Run specific test file
docker exec vocab-atlas-backend pytest tests/test_api.py -v

# Run with coverage
docker exec vocab-atlas-backend pytest tests/ --cov=services
```

## Research Questions

1. **Engineering**: Can a dynamic LOD architecture handle generation streaming while maintaining semantic fidelity?
2. **Interpretability**: Do cluster-level visualizations reveal recognizable semantic structure?

## License

MIT
