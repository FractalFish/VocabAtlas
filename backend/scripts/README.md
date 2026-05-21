# backend/scripts

Evaluation and analysis scripts for the VocabAtlas thesis (KTH VT26).

---

## eval_chapter5.py

Reproduces all quantitative results reported in Chapter 5 of the thesis.
Runs the full pipeline (UMAP + HDBSCAN + WordNet annotation + trajectory
generation) against GPT-2 small and writes two output files:

| File | Purpose |
|------|---------|
| `chapter5_results.json` | Machine-readable results (all metrics, timings, cluster composition) |
| `chapter5_results.txt`  | LaTeX-paste-ready values matching every placeholder in `ThesisWithTemplate.tex` |

### Prerequisites

- Docker stack running (`docker-compose up --build`)
- GPT-2 weights available (downloaded automatically from HuggingFace on first run)
- GPU recommended; CPU works but UMAP fitting takes ~10 min

### Run

```bash
docker exec vocab-atlas-backend python scripts/eval_chapter5.py
```

Or via docker-compose service name:

```bash
docker-compose exec -T backend-gpu python scripts/eval_chapter5.py
```

### Configuration

All parameters are declared as constants at the top of `eval_chapter5.py`
and match the experimental setup described in thesis Section 5.1.1:

| Parameter | Value | Thesis section |
|-----------|-------|----------------|
| `MODEL_ID` | `gpt2` | §5.1.1 |
| `UMAP_N_COMPONENTS` | `3` | §5.1.1 |
| `UMAP_N_NEIGHBORS` | `15` | §5.1.1 |
| `UMAP_MIN_DIST` | `0.1` | §5.1.1 |
| `UMAP_RANDOM_STATE` | `55` | §5.1.1 |
| `HDBSCAN_MIN_CLUSTER_SIZE` | `5` | §5.1.1 |
| `HDBSCAN_MIN_SAMPLES` | `1` | §5.1.1 |
| `GEN_STEPS` | `50` | §5.2 |
| `GEN_TEMP` | `1.0` | §5.2 (greedy — provider always selects argmax) |

### Committed results

`chapter5_results.json` and `chapter5_results.txt` contain the values
from the reference run used in the thesis (NVIDIA GeForce RTX 2080,
`random_state=55`). Re-running should produce identical metric values
(the random seed fixes UMAP layout); timing values will differ by hardware.

---

## evaluate_gpt2.py / evaluate_seed_difference.py

Exploratory scripts used during development to assess UMAP stability
across random seeds. Not required for thesis reproduction.
