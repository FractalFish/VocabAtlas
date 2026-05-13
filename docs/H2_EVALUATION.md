# H2 Evaluation: Trajectory Separability by Topic

**Issue:** #59  
**Date:** 2026-05-13  
**Model:** GPT-2 (HuggingFace)  
**Clustering:** HDBSCAN (min_cluster_size=30, min_samples=5) on vocabulary UMAP positions

## Hypothesis

> Trajectories for topically distinct prompts will be visually separable, and dominant clusters will be labelable with coherent semantic topics.

## Method

1. **Prompt set:** 3 topically distinct categories × 3 prompts each
   - **Technical**: hash tables, TCP/UDP, transformer architecture
   - **Literary**: sunset metaphor, ancient forest, rainy city street
   - **Factual**: French Revolution, Apollo 11, photosynthesis

2. **Generation:** 50 tokens per prompt, greedy decoding, temperature=0.7

3. **Cluster assignment:** Each trajectory step's token is mapped to its vocabulary cluster ID via the globally-stored `VocabularyClusterState.labels` array.

4. **Metric:** Jensen-Shannon Divergence (JSD) between normalized cluster histograms.
   - JSD is symmetric, bounded [0, 1] after normalisation by ln(2)
   - **Inter-topic JSD**: between average distributions of different categories
   - **Intra-topic JSD**: between trajectories within the same category

## Results

### Inter-Topic Separation

| Pair | JSD |
|------|-----|
| technical ↔ literary | **0.2939** |
| technical ↔ factual | **0.2582** |
| literary ↔ factual | **0.2545** |
| **Mean inter-topic** | **0.2688** |

### Intra-Topic Consistency

| Category | Mean JSD | Min | Max |
|----------|----------|-----|-----|
| technical | 0.3922 | 0.1588 | 0.5118 |
| literary | 0.3835 | 0.3633 | 0.4194 |
| factual | 0.3959 | 0.3700 | 0.4388 |
| **Mean intra-topic** | **0.3905** | | |

### Ratio

**Inter / Intra = 0.69**

## Interpretation

- **Inter-topic JSD (0.27)** indicates moderate divergence between topic categories. The technical↔literary pair shows the strongest separation (0.29), approaching the 0.3 threshold for "meaningfully separable."
- **Intra-topic JSD (0.39)** is unexpectedly high — trajectories within the same topic vary substantially in their cluster usage. This suggests that:
  1. Individual prompt phrasing strongly influences which vocabulary clusters are visited
  2. The 50-token generation window may not be long enough to stabilise into a consistent topic-specific cluster pattern
  3. HDBSCAN parameters (min_cluster_size=30, min_samples=5) may be too coarse, merging distinct semantic regions

## Qualitative Cluster Inspection

Dominant clusters show limited semantic coherence at the token level:

- **Cluster 121** (top across all categories): `clipping`, `extracted`, `ensure`, `contribute`, `chained` — appears to capture function-word / common-verb territory
- **Cluster 123** (strong in technical): `429`, `phans`, `377`, `yg`, `231` — numeric/fragment tokens, possibly BPE artefacts
- **Cluster 4** (mixed): `×`, `ÙĲ`, `ÙĨ`, `Û`, `Ø§` — Unicode artefacts and special characters

This suggests the vocabulary UMAP + HDBSCAN pipeline is clustering primarily by token frequency and BPE structure rather than pure semantic topic.

## Conclusion

**H2 is PARTIALLY SUPPORTED.**

There is measurable inter-topic divergence (JSD ≈ 0.27), but it does not exceed intra-topic variance. The ratio of 0.69 indicates that trajectories are about as different *within* a topic as they are *across* topics.

## Recommendations

1. **Tune HDBSCAN parameters**: Try smaller `min_cluster_size` (15–20) and `min_samples` (3–5) to increase cluster granularity
2. **Increase trajectory length**: 50 tokens may be insufficient; try 100–200 tokens to see if topic-specific cluster preferences stabilise
3. **Filter noise**: 37.5% of vocabulary tokens are classified as noise; reducing this may improve trajectory cluster signal
4. **Try embedding_space="last_hidden_states"**: The current evaluation used input embeddings; contextual embeddings may yield more semantically coherent clusters
5. **Use model with larger context window**: GPT-2's 50-token trajectories are short; a model with richer generation dynamics may produce more separable trajectories

## Reproduction

```bash
cd backend
python scripts/evaluate_trajectory_separability.py
```

The script is self-contained: it loads the model, fits vocabulary UMAP, runs clustering, generates trajectories, computes JSD, and saves a JSON results file with full histograms and cluster token lists.

## Artefacts

- `backend/scripts/evaluate_trajectory_separability.py` — evaluation script
- `backend/tests/test_trajectory_separability.py` — 14 pytest tests for JSD/histogram logic
- `backend/scripts/evaluate_trajectory_separability_results_*.json` — run output with full metrics
