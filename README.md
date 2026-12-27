# VocabAtlas

By **Ante Abdullahi** and **Khalil Khalil**, KTH Royal Institute of Technology

**Paper:** [Latent Space Visualisation of Language Models: A 3D Trajectory-Based Tool for Semantic Cluster Exploration](https://urn.kb.se/resolve?urn=urn:nbn:se:kth:diva-387801) (Bachelor's thesis, 2026) · [PDF, authors' version](paper/Abdullahi_Khalil_2026_VocabAtlas_thesis.pdf)

VocabAtlas is a web-based tool for exploring language models in three dimensions, built around the principle of progressive information disclosure. A model's full vocabulary is projected into an interactive 3D space, where tokens can be clustered and labelled — giving you a structured overview before zooming into individual tokens. This layered approach keeps the full scale of a model's vocabulary explorable rather than overwhelming. Generating text from a prompt plots each word choice as a path through that same space — every step inspectable: what was selected, what alternatives existed, and how confident the model was.

## Getting Started

### Prerequisites

- [Docker](https://docs.docker.com/get-docker/) and Docker Compose
- For GPU mode: an NVIDIA GPU with the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html) installed

### Run

```bash
# CPU (default)
docker compose --profile cpu up --build

# GPU
docker compose --profile gpu up --build
```

Open **http://localhost:5173** in your browser. The backend API and interactive docs are at **http://localhost:8000** and **http://localhost:8000/docs**.

### First use

1. Select a model provider and a model from the control panel
2. Load the model — the vocabulary will be projected into 3D space (takes a few minutes on first load, cached instantly after)
3. Explore the vocabulary map: zoom, rotate, and inspect token clusters
4. Enter a prompt and generate — watch the model's word choices appear as a live trajectory through the map
5. Click any step in the trajectory to inspect the token, its probability, and the alternatives the model considered

## Features

- **3D vocabulary map** — the model's full vocabulary projected into 3D via UMAP, cached to disk for instant reload on subsequent runs
- **Live generation trajectories** — token-by-token generation streamed as a path through the vocabulary space in real time
- **Semantic clustering** — automatic HDBSCAN clustering of the vocabulary with WordNet supersense annotation
- **Multiple embedding spaces** — choose between input embeddings or last hidden states, both mapped into the same stable coordinate space
- **Pluggable projection backends** — UMAP or PCA, with parameters configurable directly from the UI
- **Per-step inspection** — probabilities, entropy, and top alternative tokens at every generation step
- **High-performance rendering** — renders the full model vocabulary interactively in any standard web browser without degradation

## Tech Stack

| Layer | Technology |
|-------|------------|
| **Frontend** | React 19, TypeScript, Vite, Three.js, React Three Fiber, Zustand |
| **Backend** | Python 3.11, FastAPI, scikit-learn (HDBSCAN), UMAP-learn |
| **ML Models** | HuggingFace Transformers, llama.cpp (GGUF), Mock (testing) |
| **Container** | Docker, Docker Compose (cpu / gpu profiles) |

## Model Providers

| Provider | Key | Notes |
|----------|-----|-------|
| HuggingFace Transformers | `huggingface` | Default. Supports input embeddings and last hidden states. |
| llama.cpp | `llama-cpp` | Local GGUF models. Place model files in the `/models` volume. |
| Mock | `mock` | Deterministic random embeddings. No model files needed, useful for testing. |

## Authors and Citation

VocabAtlas was created by Ante Abdullahi and Khalil Khalil as part of their bachelor's thesis at KTH Royal Institute of Technology, Stockholm. If you use it in your work, please cite the [thesis](https://urn.kb.se/resolve?urn=urn:nbn:se:kth:diva-387801):

```bibtex
@thesis{abdullahi2026vocabatlas,
  author      = {Abdullahi, Ante and Khalil, Khalil},
  title       = {Latent Space Visualisation of Language Models: A {3D} Trajectory-Based Tool for Semantic Cluster Exploration},
  type        = {Bachelor's thesis},
  institution = {KTH Royal Institute of Technology},
  year        = {2026},
  number      = {TRITA-EECS-EX 2026:260},
  url         = {https://urn.kb.se/resolve?urn=urn:nbn:se:kth:diva-387801}
}
```

## License

[GNU Affero General Public License v3.0 (AGPL-3.0)](LICENSE)

Free to use and modify under AGPL-3.0. Any use as a network service or within a product requires releasing the full source under the same license. For commercial use without this requirement, contact the authors for a commercial licence.
