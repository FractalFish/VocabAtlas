# backend/scripts

Evaluation and figure-generation scripts for the [VocabAtlas thesis](https://urn.kb.se/resolve?urn=urn:nbn:se:kth:diva-387801) by Ante Abdullahi and Khalil Khalil.

---

## eval_sweep.py

Reproduces all quantitative results reported in the thesis evaluation. Runs the full pipeline (UMAP + HDBSCAN + WordNet annotation + trajectory generation) against GPT-2 and writes two output files:

| File | Purpose |
|------|---------|
| `evaluation_results.json` | Machine-readable results (all metrics, timings, cluster composition) |
| `evaluation_results.txt` | LaTeX-ready values matching every placeholder in the thesis template |

### Run

```bash
docker exec vocab-atlas-backend python scripts/eval_sweep.py

# With full per-cluster diagnostics
docker exec vocab-atlas-backend python scripts/eval_sweep.py --augment-primary
```

### Configuration

All parameters are declared as constants at the top of `eval_sweep.py` and match the experimental setup in thesis Section 5.1.1:

| Parameter | Value |
|-----------|-------|
| `MODEL_ID` | `gpt2` |
| `UMAP_N_COMPONENTS` | `3` |
| `UMAP_N_NEIGHBORS` | `15` |
| `UMAP_MIN_DIST` | `0.1` |
| `UMAP_RANDOM_STATE` | `55` |
| `HDBSCAN_MIN_CLUSTER_SIZE` | `5` |
| `HDBSCAN_MIN_SAMPLES` | `1` |
| `GEN_STEPS` | `50` |
| `GEN_TEMP` | `1.0` |

The committed `evaluation_results.json` and `evaluation_results.txt` are from the reference run used in the thesis. Re-running produces identical metric values; timing values will differ by hardware.

---

## generate_figures.py

Generates all thesis figures from `evaluation_results.json`.

### Run

```bash
docker exec vocab-atlas-backend python scripts/generate_figures.py
```
