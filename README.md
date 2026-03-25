# Latent_Lens - 3D Visualization of LLM Generation Trajectories

A KTH degree project (VT26) for visualizing LLM latent space and generation trajectories using dynamic Level-of-Detail (LOD) rendering.

## Quick Start

### Docker (Recommended)
```bash
docker-compose up --build
```
- Frontend: http://localhost:5173
- Backend API: http://localhost:8000
- API Docs: http://localhost:8000/docs

### Running Tests
```bash
# Inside container
docker-compose exec backend pytest tests/ -v

# Or locally
cd backend && pip install -r requirements.txt && pytest tests/ -v
```

## Tech Stack

| Layer | Technology |
|-------|------------|
| **Frontend** | React 18, TypeScript, Vite, React Three Fiber (R3F), Zustand |
| **Backend** | Python 3.11, FastAPI, scikit-learn, UMAP-learn |
| **ML Models** | Mock (testing), HuggingFace Transformers, llama.cpp (optional) |
| **Container** | Docker, docker-compose |
| **Testing** | pytest |

## Project Structure

```
Latent_Lens/
├── backend/
│   ├── api/           # FastAPI routes & models
│   ├── services/      # Business logic
│   │   ├── providers/    # Model abstraction (mock, HF, llama.cpp)
│   │   ├── clustering.py # DBSCAN clustering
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

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/health` | GET | Health check |
| `/api/embed` | POST | Generate embedding for text |
| `/api/embed/batch` | POST | Generate embeddings for multiple texts |
| `/api/cluster` | POST | Cluster embeddings (DBSCAN) |
| `/api/reduce` | POST | Reduce dimensions (UMAP) |
| `/api/load-model` | POST | Load a model provider |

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
pytest tests/ -v

# Run specific test file
pytest tests/test_api.py -v

# Run with coverage
pytest tests/ --cov=services
```

## Research Questions

1. **Engineering**: Can a dynamic LOD architecture handle generation streaming while maintaining semantic fidelity?
2. **Interpretability**: Do cluster-level visualizations reveal recognizable semantic structure?

## License

MIT
