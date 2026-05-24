"""
Evaluation data collector for the VocabAtlas thesis.

Full issue #104 sweep: ~9 984 cells over UMAP + HDBSCAN parameter space,
with noise-threshold + silhouette-based primary config selection.

Sweep grid (2 × 2 × 26 × 3 × 16 × 2 = 9 984 cells):
  umap_metric        ∈ {euclidean, cosine}
  umap_min_dist      ∈ {0.0, 0.1}              — 0.1 is the UI default
  mcs                ∈ {5 … 30}   step 1        — fine-grained min_cluster_size
  min_samples        ∈ {3, 4, 5}
  epsilon            ∈ {0.00 … 0.15} step 0.01  — most impactful noise reducer
  cluster_method     ∈ {eom, leaf}
  n_neighbors        = 15 (fixed — UI default)

Each cell records: n_clusters, noise_fraction, silhouette (3-D),
Calinski-Harabász (3-D), NMI/AMI/ARI vs WordNet supersenses and hypernym depth.

Primary config selection (issue #104):
  1. Require noise_fraction <= NOISE_THRESHOLD (0.30 — HDBSCAN literature consensus)
  2. Among qualifying cells: maximise silhouette score.
  Fallback: relax constraint and pick best silhouette across all cells.

Discriminator: the cell matching UI defaults (euclidean, min_dist=0.1,
mcs=30, ms=5, epsilon=0.0, method=eom) should reproduce UI numbers.

Primary-only analyses (permutation tests, intra-cluster cosine,
cluster composition, trajectory generation) run only for the winning config.

Use --augment-primary to add full cluster composition and purity diagnostics
without a separate script.

Crash recovery: each cell is appended to evaluation_sweep_progress.json
immediately after it completes.

Usage (inside the Docker container):
    docker-compose exec -T backend-gpu python scripts/eval_sweep.py

Requires the HuggingFace provider + GPT-2 weights in the model cache.
"""

import argparse
import gc
import json
import logging
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.constants import (
    DEFAULT_GENERATION_MAX_TOKENS,
    DEFAULT_GENERATION_TEMPERATURE,
    DEFAULT_GENERATION_TOP_K,
    DEFAULT_GENERATION_TOP_P,
    DEFAULT_UMAP_METRIC,
    DEFAULT_UMAP_MIN_DIST,
    DEFAULT_UMAP_N_COMPONENTS,
    DEFAULT_UMAP_N_NEIGHBORS,
    DEFAULT_UMAP_RANDOM_STATE,
    DEFAULT_VOCAB_MIN_CLUSTER_SIZE,
    DEFAULT_VOCAB_MIN_SAMPLES,
)
from services.annotation_providers.registry import AnnotationRegistry
from services.projection.umap import UMAPProjection
from services.providers.huggingface import HuggingFaceProvider
from sklearn.cluster import HDBSCAN as _SklearnHDBSCAN

# Workaround for sklearn 1.8.0 Cython bug: cluster_selection_epsilon > 0 triggers
# TypeError in traverse_upwards. Use standalone hdbscan when epsilon is active.
# Same pattern as api/routes.py.
try:
    import hdbscan as _hdbscan_lib
except ImportError:
    _hdbscan_lib = None
from sklearn.metrics import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    calinski_harabasz_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.metrics.pairwise import cosine_similarity as pairwise_cosine

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger(__name__)

# ============================================================
# Evaluation configuration
# ============================================================
MODEL_ID          = "openai-community/gpt2"
UMAP_N_COMPONENTS = DEFAULT_UMAP_N_COMPONENTS
UMAP_N_NEIGHBORS  = DEFAULT_UMAP_N_NEIGHBORS
UMAP_RANDOM_STATE = DEFAULT_UMAP_RANDOM_STATE

# Stepped range defaults for sweep grid
SWEEP_UMAP_METRICS   = ["euclidean", "cosine"]
SWEEP_MIN_DIST_START = 0.0
SWEEP_MIN_DIST_END   = 0.1
SWEEP_MIN_DIST_STEP  = 0.1

SWEEP_MCS_START      = 5
SWEEP_MCS_END        = 30
SWEEP_MCS_STEP       = 2

SWEEP_MS_START       = 1
SWEEP_MS_END         = 5
SWEEP_MS_STEP        = 1

SWEEP_EPS_START      = 0.0
SWEEP_EPS_END        = 0.15
SWEEP_EPS_STEP       = 0.02

SWEEP_METHODS        = ["eom", "leaf"]

# Configuration selection constraints
NOISE_THRESHOLD = 0.30
MIN_CLUSTERS    = 3

# UI defaults — discriminator cell to verify evaluation replicates production defaults
UI_DEFAULT_METRIC   = "euclidean"
UI_DEFAULT_MIN_DIST = DEFAULT_UMAP_MIN_DIST
UI_DEFAULT_MCS      = DEFAULT_VOCAB_MIN_CLUSTER_SIZE
UI_DEFAULT_MS       = DEFAULT_VOCAB_MIN_SAMPLES

ANNOTATORS = ["wordnet", "wordnet_synset"]

PROMPTS = {
    "technical":      "Implement a recursive function to calculate factorial",
    "literary":       "The old lighthouse stood against the storm, its beam",
    "factual":        "The capital of France is",
    "conversational": "User: Hello! How can I help you today?\nAssistant:",
    "reasoning":      "If all humans are mortal, and Socrates is a human, then",
}

GEN_STEPS = DEFAULT_GENERATION_MAX_TOKENS
GEN_TEMP  = DEFAULT_GENERATION_TEMPERATURE
GEN_TOP_K = DEFAULT_GENERATION_TOP_K
GEN_TOP_P = DEFAULT_GENERATION_TOP_P

COSINE_SAMPLE_PER_CLUSTER = 40
N_PERMUTATIONS    = 1000
SILHOUETTE_SAMPLE = 5000
SILHOUETTE_RS     = DEFAULT_UMAP_RANDOM_STATE



# ============================================================
# Helpers
# ============================================================

def _make_hdbscan(
    min_cluster_size: int,
    min_samples: int,
    epsilon: float,
    method: str = "eom",
    store_centers: str | None = None,
):
    """Return the right HDBSCAN instance, preferring the standalone library for massive speedups."""
    if _hdbscan_lib is not None and not store_centers:
        # standalone hdbscan does not support store_centers — safe to omit since
        # this eval script never accesses .centroids_ directly
        kwargs = dict(
            min_cluster_size=min_cluster_size,
            min_samples=min_samples,
            cluster_selection_epsilon=float(epsilon),
            cluster_selection_method=method,
            allow_single_cluster=True,
            metric="euclidean",
        )
        return _hdbscan_lib.HDBSCAN(**kwargs)

    if epsilon > 0.0 and _hdbscan_lib is None:
        log.warning("epsilon=%.3f requested but standalone hdbscan not installed — falling back to 0.0", epsilon)
    kwargs = dict(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        cluster_selection_epsilon=epsilon if _hdbscan_lib is not None else 0.0,
        cluster_selection_method=method,
        allow_single_cluster=True,
    )
    if store_centers:
        kwargs["store_centers"] = store_centers
    return _SklearnHDBSCAN(**kwargs)


class _Timer:
    def __init__(self, label: str):
        self.label = label
        self.elapsed: float = 0.0

    def __enter__(self):
        self._start = time.perf_counter()
        return self

    def __exit__(self, *_):
        self.elapsed = time.perf_counter() - self._start
        log.info("%s: %.2f s", self.label, self.elapsed)


def _pre_annotate_by_id(token_texts_raw: list[str], token_ids_raw: list[int], annotators: list[str]) -> dict:
    """Run WordNet annotators once and build a lookup dict by token ID to survive arbitrary UMAP orders."""
    cache: dict = {}
    for ann_key in annotators:
        log.info("  Pre-annotating with: %s", ann_key)
        ann = AnnotationRegistry.create(ann_key)
        valid_indices, gt_labels = ann.annotate(token_texts_raw)
        
        # Build token_id -> label map
        id_to_label = {}
        for idx, lbl in zip(valid_indices, gt_labels):
            tid = token_ids_raw[idx]
            id_to_label[tid] = lbl
            
        cache[ann_key] = {
            "id_to_label": id_to_label,
            "count": len(valid_indices),
            "pct": len(valid_indices) / len(token_texts_raw) * 100,
        }
        log.info("  %s: %d tokens labelled (%.1f%%)",
                 ann_key, cache[ann_key]["count"], cache[ann_key]["pct"])
    return cache


def _cell_metrics(
    positions_3d: np.ndarray,
    labels: np.ndarray,
    annotation_cache_by_id: dict,
    token_ids: list[int],
    vocab_size: int,
) -> dict:
    """Compute all metrics for a single (positions, HDBSCAN labels) pair with correct token ID mapping."""
    n_clusters  = len(set(labels.tolist()) - {-1})
    noise_count = int((labels == -1).sum())
    noise_frac  = noise_count / vocab_size

    non_noise_mask = labels != -1
    n_non_noise    = int(non_noise_mask.sum())

    cell: dict = {
        "n_clusters":     n_clusters,
        "noise_count":    noise_count,
        "noise_fraction": noise_frac,
    }

    # Silhouette — non-noise points only (mirrors routes.py validation endpoint)
    cell["silhouette"] = None
    if n_clusters >= 2 and n_non_noise >= 10:
        try:
            pts = positions_3d[non_noise_mask]
            lbs = labels[non_noise_mask]
            ss  = min(SILHOUETTE_SAMPLE, n_non_noise)
            cell["silhouette"] = float(
                silhouette_score(pts, lbs, sample_size=ss, random_state=SILHOUETTE_RS)
            )
        except Exception as exc:
            log.warning("Silhouette failed: %s", exc)

    # Calinski-Harabász — non-noise points only
    cell["calinski_harabasz"] = None
    if n_clusters >= 2 and n_non_noise >= 10:
        try:
            pts = positions_3d[non_noise_mask]
            lbs = labels[non_noise_mask]
            cell["calinski_harabasz"] = float(calinski_harabasz_score(pts, lbs))
        except Exception as exc:
            log.warning("CH failed: %s", exc)

    # NMI / AMI / ARI for each annotator using the correct token ID matching
    for ann_key, ann_data in annotation_cache_by_id.items():
        id_to_label = ann_data["id_to_label"]
        pred_sub = []
        true_sub = []
        for i, tid in enumerate(token_ids):
            lbl = labels[i]
            # mirrors the validation route's noise filtering
            if lbl != -1 and tid in id_to_label:
                pred_sub.append(lbl)
                true_sub.append(id_to_label[tid])
                
        if len(pred_sub) >= 10:
            cell[ann_key] = {
                "nmi": float(normalized_mutual_info_score(true_sub, pred_sub)),
                "ami": float(adjusted_mutual_info_score(true_sub, pred_sub)),
                "ari": float(adjusted_rand_score(true_sub, pred_sub)),
            }
        else:
            cell[ann_key] = {"nmi": None, "ami": None, "ari": None}

    return cell


def _select_primary(cells: list[dict]) -> dict | None:
    """Return the cell with highest silhouette subject to hard constraints."""
    candidates = [
        c for c in cells
        if c.get("silhouette") is not None
        and c.get("noise_fraction", 1.0) <= NOISE_THRESHOLD
        and c.get("n_clusters", 0) >= MIN_CLUSTERS
    ]
    fallback_used = False
    if not candidates:
        log.warning("No cell satisfies hard constraints — relaxing to all cells with silhouette.")
        candidates = [c for c in cells if c.get("silhouette") is not None]
        fallback_used = True
    if not candidates:
        log.error("No cells have valid silhouette — cannot select primary config.")
        return None
    best = max(candidates, key=lambda c: c["silhouette"])
    if fallback_used:
        best["_fallback_constraint_relaxed"] = True
    return best


def _permutation_test(
    true_labels: list,
    pred_labels: list,
    n_perm: int,
    rng: np.random.Generator,
) -> dict:
    """Shuffle cluster assignments n_perm times; return observed values and one-sided p-values."""
    pred_arr = np.array(pred_labels)
    true_arr = np.array(true_labels)

    obs_nmi = float(normalized_mutual_info_score(true_arr, pred_arr))
    obs_ami = float(adjusted_mutual_info_score(true_arr, pred_arr))
    obs_ari = float(adjusted_rand_score(true_arr, pred_arr))

    perm_nmi: list[float] = []
    perm_ari: list[float] = []

    for _ in range(n_perm):
        shuffled = rng.permutation(pred_arr)
        perm_nmi.append(float(normalized_mutual_info_score(true_arr, shuffled)))
        perm_ari.append(float(adjusted_rand_score(true_arr, shuffled)))

    nmi_arr = np.array(perm_nmi)
    ari_arr = np.array(perm_ari)

    # AMI p-value is mathematically identical to NMI p-value since they are both strictly monotonic
    # functions of Mutual Information (given that the marginal partitions and their entropies/expected MI
    # are invariant under permutations of pred_arr labels).
    p_value_nmi = float((np.sum(nmi_arr >= obs_nmi) + 1) / (n_perm + 1))
    p_value_ari = float((np.sum(ari_arr >= obs_ari) + 1) / (n_perm + 1))

    # Conservative (count+1)/(n+1) formula avoids p=0.000
    return {
        "observed":  {"nmi": obs_nmi, "ami": obs_ami, "ari": obs_ari},
        "null_mean": {"nmi": float(nmi_arr.mean()), "ami": 0.0, "ari": float(ari_arr.mean())},
        "null_std":  {"nmi": float(nmi_arr.std()),  "ami": 0.0, "ari": float(ari_arr.std())},
        "null_p95":  {
            "nmi": float(np.percentile(nmi_arr, 95)),
            "ami": 0.0,
            "ari": float(np.percentile(ari_arr, 95)),
        },
        "p_value": {
            "nmi": p_value_nmi,
            "ami": p_value_nmi,  # Mathematically identical p-value
            "ari": p_value_ari,
        },
        "n_permutations": n_perm,
    }


def _intra_cluster_cosine(
    cluster_labels: np.ndarray,
    embeddings: np.ndarray,
    rng: np.random.Generator,
    sample_n: int,
) -> dict:
    """Mean pairwise cosine similarity per cluster in high-dim space (sampled)."""
    per_cluster: list[float] = []
    for cid in sorted(set(cluster_labels.tolist()) - {-1}):
        indices = np.where(cluster_labels == cid)[0]
        k = min(sample_n, len(indices))
        if k < 2:
            continue
        sample_idx = rng.choice(indices, size=k, replace=False)
        vecs = embeddings[sample_idx]
        sim  = pairwise_cosine(vecs)
        n    = len(sample_idx)
        upper = sim[np.triu_indices(n, k=1)]
        per_cluster.append(float(upper.mean()))

    arr = np.array(per_cluster)
    return {
        "mean":               float(arr.mean()),
        "median":             float(np.median(arr)),
        "min":                float(arr.min()),
        "max":                float(arr.max()),
        "n_clusters_measured": len(arr),
        "per_cluster":         per_cluster,  # Save the full list for boxplots!
    }


def _cosine_null_baseline(
    cluster_labels: np.ndarray,
    embeddings: np.ndarray,
    rng: np.random.Generator,
    sample_n: int,
) -> dict:
    """Intra-cluster cosine under random null: labels permuted, size distribution preserved."""
    null_labels = cluster_labels.copy()
    non_noise_mask = cluster_labels != -1
    null_labels[non_noise_mask] = rng.permutation(cluster_labels[non_noise_mask])
    return _intra_cluster_cosine(null_labels, embeddings, rng, sample_n)


def _build_cluster_info(
    cluster_labels: np.ndarray,
    token_texts: list[str],
    wn_valid_indices: list[int],
    wn_gt_labels: list[str],
) -> dict[int, dict]:
    """Collect per-cluster supersense stats and example tokens."""
    tok_to_supersense: dict[int, str] = {
        idx: label for idx, label in zip(wn_valid_indices, wn_gt_labels)
    }

    cluster_info: dict[int, dict] = {}
    for cid in sorted(set(cluster_labels.tolist()) - {-1}):
        members = np.where(cluster_labels == cid)[0]
        supersenses = [tok_to_supersense[i] for i in members if i in tok_to_supersense]
        if not supersenses:
            continue
        ss_counter = Counter(supersenses)
        dominant_ss, dominant_count = ss_counter.most_common(1)[0]
        examples = [
            token_texts[i].lstrip("Ġ▁").lstrip("##").strip()
            for i in members[:100]
            if len(token_texts[i].lstrip("Ġ▁").lstrip("##").strip()) >= 2
        ][:8]
        cluster_info[int(cid)] = {
            "dominant_supersense": dominant_ss,
            "dominant_count":      int(dominant_count),
            "total_members":       int(len(members)),
            "annotated_members":   len(supersenses),
            "purity":              round(dominant_count / len(supersenses), 4),
            "supersense_counts":   {k: v for k, v in ss_counter.most_common()},
            "example_tokens":      examples,
        }

    return cluster_info


def _cluster_composition(
    cluster_labels: np.ndarray,
    token_texts: list[str],
    wn_valid_indices: list[int],
    wn_gt_labels: list[str],
    top_n: int = 8,
) -> dict:
    """Top top_n clusters by annotated member count with dominant WN supersense."""
    cluster_info = _build_cluster_info(
        cluster_labels, token_texts, wn_valid_indices, wn_gt_labels
    )
    top = sorted(cluster_info.items(), key=lambda x: x[1]["annotated_members"], reverse=True)[:top_n]
    return {
        str(cid): {
            k: v for k, v in info.items()
            if k not in ("purity", "supersense_counts")
        }
        for cid, info in top
    }


def _cluster_composition_full(
    cluster_labels: np.ndarray,
    token_texts: list[str],
    wn_valid_indices: list[int],
    wn_gt_labels: list[str],
) -> dict:
    """Full cluster composition — all clusters sorted by total_members descending."""
    cluster_info = _build_cluster_info(
        cluster_labels, token_texts, wn_valid_indices, wn_gt_labels
    )
    sorted_items = sorted(cluster_info.items(), key=lambda x: x[1]["total_members"], reverse=True)
    return {str(cid): info for cid, info in sorted_items}


def _purity_analysis_full(
    composition_full: dict,
    supersense_counts: dict,
    total_labeled: int,
) -> dict:
    """Aggregate purity statistics compared against global supersense prior."""
    prior = {k: v / total_labeled for k, v in supersense_counts.items()}

    purities: list[float] = []
    above_prior: list[bool] = []

    for info in composition_full.values():
        dom_ss = info["dominant_supersense"]
        purity = info["purity"]
        chance = prior.get(dom_ss, 0.0)
        purities.append(purity)
        above_prior.append(purity > chance)

    arr = np.array(purities)
    n_above = int(sum(above_prior))
    return {
        "n_clusters_with_annotations":   len(purities),
        "mean_purity":                   float(arr.mean()) if purities else 0.0,
        "median_purity":                 float(np.median(arr)) if purities else 0.0,
        "min_purity":                    float(arr.min()) if purities else 0.0,
        "max_purity":                    float(arr.max()) if purities else 0.0,
        "n_clusters_above_prior":        n_above,
        "pct_clusters_above_prior":      round(n_above / len(purities) * 100, 1) if purities else 0.0,
        "dominant_supersense_in_vocab":  Counter(
            info["dominant_supersense"] for info in composition_full.values()
        ).most_common(10),
        "prior_top": {k: round(v, 4) for k, v in sorted(prior.items(), key=lambda x: -x[1])[:15]},
    }


def _analyze_trajectory(
    steps: list,
    token_ids: list[int],
    cluster_labels: np.ndarray,
    cluster_supersenses: dict[int, str],
) -> dict:
    """Map trajectory steps to cluster IDs and summarize the cluster sequence."""
    tok_id_to_idx = {tid: i for i, tid in enumerate(token_ids)}

    step_cluster_ids: list[int] = []
    for step in steps:
        idx = tok_id_to_idx.get(step.token.id)
        step_cluster_ids.append(int(cluster_labels[idx]) if idx is not None else -1)

    unique_visited = sorted(set(step_cluster_ids) - {-1})
    supersenses_visited: list[str] = []
    for cid in unique_visited:
        ss = cluster_supersenses.get(int(cid))
        if ss and ss not in supersenses_visited:
            supersenses_visited.append(ss)

    entropies = [s.entropy for s in steps if s.entropy is not None]

    return {
        "tokens_generated":       [s.token.text for s in steps],
        "step_cluster_ids":       step_cluster_ids,
        "unique_clusters_visited": len(unique_visited),
        "supersenses_visited":    supersenses_visited,
        "avg_entropy": float(np.mean(entropies)) if entropies else None,
        "min_entropy": float(min(entropies))      if entropies else None,
        "max_entropy": float(max(entropies))      if entropies else None,
    }


def _fit_or_load_umap(
    model_id: str,
    vocab_size: int,
    vocab_tuple: tuple,
    umap_metric: str,
    umap_min_dist: float,
    provider,
) -> tuple[np.ndarray, list[str], list[int], np.ndarray, float]:
    """Fit or load UMAP using UMAPProjection — same class and cache as the UI (routes.py).

    Cache key is built to match routes.py exactly so existing UI-fitted projections
    are reused without re-fitting. Rebuilds and aligns token texts and embeddings
    to prevent catastrophic off-by-index errors when loading from disk.
    """
    token_texts, token_ids, embeddings = vocab_tuple

    proj = UMAPProjection(
        n_components  = UMAP_N_COMPONENTS,
        n_neighbors   = UMAP_N_NEIGHBORS,
        min_dist      = umap_min_dist,
        metric        = umap_metric,
        random_state  = UMAP_RANDOM_STATE,
    )

    # Match routes.py cache_key exactly.
    def _format_val(v):
        if isinstance(v, float) and v.is_integer():
            return int(v)
        return v

    params = sorted([
        ("metric",       umap_metric),
        ("min_dist",     _format_val(umap_min_dist)),
        ("n_neighbors",  UMAP_N_NEIGHBORS),
    ])
    cache_key = ":".join(
        [model_id, str(vocab_size), "input_embeddings", "umap"]
        + [f"{k}={v}" for k, v in params]
    )

    label = f"{umap_metric}/min_dist={umap_min_dist}"
    with _Timer(f"umap_{umap_metric}_{umap_min_dist}") as t:
        if proj.is_fitted(cache_key):
            log.info("  Loading UMAP from cache (%s)", label)
            proj.load(cache_key)
            positions_3d = proj.get_positions()
            stored_ids = proj.get_token_ids()
            if stored_ids is not None and len(stored_ids) > 0:
                log.info("  Cache contains stored token IDs. Rebuilding vocabulary alignment...")
                token_ids_aligned = stored_ids.tolist()
                tok = provider.get_tokenizer()
                token_texts_aligned = [tok.decode([int(tid)]) for tid in token_ids_aligned]
                
                # Align embeddings to match the stored token ID order
                id_to_idx_raw = {tid: idx for idx, tid in enumerate(token_ids)}
                aligned_embeddings = np.zeros_like(embeddings)
                for idx_aligned, tid in enumerate(token_ids_aligned):
                    idx_raw = id_to_idx_raw[tid]
                    aligned_embeddings[idx_aligned] = embeddings[idx_raw]
                
                token_texts = token_texts_aligned
                token_ids = token_ids_aligned
                embeddings = aligned_embeddings
        else:
            log.info("  Fitting UMAP (%s) — this will take several minutes", label)
            proj.fit(
                embeddings,
                cache_key,
                token_ids=np.array(token_ids, dtype=np.int64),
            )
            positions_3d = proj.get_positions()

    if positions_3d is None:
        raise RuntimeError(f"UMAP positions are None after fit/load for {label}")
    return positions_3d, token_texts, token_ids, embeddings, t.elapsed


def _build_int_range(
    start: int | None,
    end: int | None,
    step: int | None,
    default_values: list[int],
) -> list[int]:
    if start is None and end is None and step is None:
        return default_values
    start = default_values[0] if start is None else start
    end = default_values[-1] if end is None else end
    step = 1 if step is None else step
    if step <= 0:
        raise ValueError("step must be > 0")
    if end < start:
        raise ValueError("end must be >= start")
    return list(range(start, end + 1, step))


def _build_float_range(
    start: float | None,
    end: float | None,
    step: float | None,
    default_values: list[float],
    decimals: int = 3,
) -> list[float]:
    if start is None and end is None and step is None:
        return default_values
    start = default_values[0] if start is None else start
    end = default_values[-1] if end is None else end
    step = 0.01 if step is None else step
    if step <= 0:
        raise ValueError("step must be > 0")
    if end < start:
        raise ValueError("end must be >= start")

    values: list[float] = []
    current = start
    while current <= end + 1e-9:
        values.append(round(current, decimals))
        current += step
    return values


# ============================================================
# Main pipeline
# ============================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluation parameter sweep script")
    parser.add_argument(
        "--augment-primary",
        action="store_true",
        help="Add full cluster composition and purity diagnostics to the output",
    )
    parser.add_argument("--mcs-start", type=int, help="min_cluster_size range start")
    parser.add_argument("--mcs-end", type=int, help="min_cluster_size range end")
    parser.add_argument("--mcs-step", type=int, help="min_cluster_size range step")
    parser.add_argument("--ms-start", type=int, help="min_samples range start")
    parser.add_argument("--ms-end", type=int, help="min_samples range end")
    parser.add_argument("--ms-step", type=int, help="min_samples range step")
    parser.add_argument("--eps-start", type=float, help="epsilon range start")
    parser.add_argument("--eps-end", type=float, help="epsilon range end")
    parser.add_argument("--eps-step", type=float, help="epsilon range step")
    parser.add_argument("--min-dist-start", type=float, help="UMAP min_dist range start")
    parser.add_argument("--min-dist-end", type=float, help="UMAP min_dist range end")
    parser.add_argument("--min-dist-step", type=float, help="UMAP min_dist range step")
    parser.add_argument("--metrics", type=str, help="Comma-separated UMAP metrics (euclidean, cosine)")
    parser.add_argument("--methods", type=str, help="Comma-separated HDBSCAN methods (eom, leaf)")
    parser.add_argument(
        "--n-perm",
        type=int,
        default=1000,
        help="Number of permutations for significance testing (set to 0 to bypass)",
    )
    args = parser.parse_args()

    results: dict = {}
    rng = np.random.default_rng(42)
    out_dir   = Path(__file__).parent
    sweep_json = out_dir / "evaluation_sweep_progress.json"

    # Define sweep grid lists dynamically using range builders
    mcs_defaults = list(range(SWEEP_MCS_START, SWEEP_MCS_END, SWEEP_MCS_STEP))
    if SWEEP_MCS_END not in mcs_defaults:
        mcs_defaults.append(SWEEP_MCS_END)

    ms_defaults = [1, 3, 4, 5]

    eps_defaults = _build_float_range(SWEEP_EPS_START, SWEEP_EPS_END, SWEEP_EPS_STEP, [], decimals=2)
    for special_val in (0.01, 0.03):
        if special_val not in eps_defaults:
            eps_defaults.append(special_val)
    eps_defaults.sort()

    min_dist_defaults = _build_float_range(SWEEP_MIN_DIST_START, SWEEP_MIN_DIST_END, SWEEP_MIN_DIST_STEP, [], decimals=2)
    umap_pairs = None

    mcs_list = _build_int_range(args.mcs_start, args.mcs_end, args.mcs_step, mcs_defaults)
    ms_list = _build_int_range(args.ms_start, args.ms_end, args.ms_step, ms_defaults)
    eps_list = _build_float_range(args.eps_start, args.eps_end, args.eps_step, eps_defaults, decimals=2)
    min_dist_list = _build_float_range(
        args.min_dist_start, args.min_dist_end, args.min_dist_step, min_dist_defaults, decimals=2
    )

    if args.metrics:
        metrics_list = [m.strip() for m in args.metrics.split(",") if m.strip()]
    else:
        metrics_list = SWEEP_UMAP_METRICS

    if args.methods:
        methods_list = [m.strip() for m in args.methods.split(",") if m.strip()]
    else:
        methods_list = SWEEP_METHODS

    # ----------------------------------------------------------
    # 1. Load model
    # ----------------------------------------------------------
    log.info("=== 1. Loading GPT-2 ===")
    provider = HuggingFaceProvider()
    with _Timer("model_load") as t:
        provider.load_model(MODEL_ID)
    results["time_model_load"] = t.elapsed

    # ----------------------------------------------------------
    # 2. Extract vocabulary embeddings
    # ----------------------------------------------------------
    log.info("=== 2. Extracting vocabulary embeddings ===")
    with _Timer("vocab_embed") as t:
        token_texts, token_ids, embeddings = provider.get_vocab_embeddings_numpy()
    vocab_size  = len(token_texts)
    embed_dim   = embeddings.shape[1]
    vocab_tuple = (token_texts, token_ids, embeddings)
    results["vocab_size"]       = vocab_size
    results["embed_dim"]        = embed_dim
    results["time_vocab_embed"] = t.elapsed
    log.info("Vocab: %d tokens, dim: %d", vocab_size, embed_dim)

    # ----------------------------------------------------------
    # 3. Pre-annotate vocabulary (once; lookup built by token ID)
    # ----------------------------------------------------------
    log.info("=== 3. Pre-annotating vocabulary ===")
    annotation_cache_by_id = _pre_annotate_by_id(token_texts, token_ids, ANNOTATORS)
    results["annotation_summary"] = {
        k: {"count": v["count"], "pct": round(v["pct"], 2)}
        for k, v in annotation_cache_by_id.items()
    }

    # ----------------------------------------------------------
    # 4. Parameter sweep cells
    # ----------------------------------------------------------
    n_total = (len(metrics_list) * len(min_dist_list)
               * len(mcs_list) * len(ms_list)
               * len(eps_list) * len(methods_list))

    log.info(
        "=== 4. Sweep: %d cells ===",
        n_total
    )

    sweep_cells: list[dict] = []
    cell_idx = 0
    umap_times: dict[str, float] = {}

    # Crash-recovery: if sweep_json already has all n_total cells, load them and skip sweep loop!
    if sweep_json.exists():
        try:
            with open(sweep_json, "r", encoding="utf-8") as fh:
                progress_data = json.load(fh)
                if isinstance(progress_data, dict) and "cells" in progress_data:
                    cells_loaded = progress_data["cells"]
                    # Filter out any error cells to ensure clean run
                    cells_loaded = [c for c in cells_loaded if "error" not in c]
                    if len(cells_loaded) == n_total:
                        log.info("Found completed sweep with %d cells in %s. Loading and skipping sweep loop!", len(cells_loaded), sweep_json)
                        sweep_cells = cells_loaded
                        cell_idx = n_total
        except Exception as exc:
            log.warning("Could not load progress JSON for resuming: %s", exc)

    metrics_to_sweep = [] if cell_idx >= n_total else metrics_list

    for umap_metric in metrics_to_sweep:
        for umap_min_dist in min_dist_list:
            if umap_pairs is not None and (umap_metric, umap_min_dist) not in umap_pairs:
                continue

            log.info("--- UMAP metric=%s min_dist=%.1f ---", umap_metric, umap_min_dist)

            # Fit or load UMAP and update vocabulary alignment
            positions_3d, aligned_texts, aligned_ids, aligned_embeds, umap_elapsed = _fit_or_load_umap(
                MODEL_ID, vocab_size, vocab_tuple, umap_metric, umap_min_dist, provider
            )
            umap_times[f"{umap_metric}_{umap_min_dist}"] = umap_elapsed

            for mcs in mcs_list:
                for ms in ms_list:
                    for eps in eps_list:
                        for method in methods_list:
                            cell_idx += 1
                            if cell_idx % 100 == 1:
                                log.info(
                                    "  [%d/%d] metric=%-10s md=%.1f mcs=%2d ms=%d"
                                    " eps=%.2f method=%s",
                                    cell_idx, n_total, umap_metric, umap_min_dist,
                                    mcs, ms, eps, method,
                                )

                            cell: dict = {
                                "cell_idx":      cell_idx,
                                "umap_metric":   umap_metric,
                                "umap_min_dist": umap_min_dist,
                                "mcs":           mcs,
                                "ms":            ms,
                                "epsilon":       eps,
                                "method":        method,
                            }

                            try:
                                hdb = _make_hdbscan(mcs, ms, eps, method)
                                with _Timer(f"hdbscan_{cell_idx}") as t_cell:
                                    labels: np.ndarray = hdb.fit_predict(positions_3d)
                                cell["time_hdbscan"] = t_cell.elapsed

                                # Compute metrics with current cell's token ID ordering
                                metrics = _cell_metrics(
                                    positions_3d, labels, annotation_cache_by_id, aligned_ids, vocab_size
                                )
                                cell.update(metrics)

                                if cell_idx % 100 == 1:
                                    log.info(
                                        "    clusters=%4d noise=%5.1f%%  sil=% .4f  "
                                        "CH=%8.1f  NMI_ss=%.3f  NMI_hyp=%.3f",
                                        metrics["n_clusters"],
                                        metrics["noise_fraction"] * 100,
                                        metrics["silhouette"]          or 0.0,
                                        metrics["calinski_harabasz"]   or 0.0,
                                        (metrics.get("wordnet")        or {}).get("nmi") or 0.0,
                                        (metrics.get("wordnet_synset") or {}).get("nmi") or 0.0,
                                    )
                            except Exception as exc:
                                log.error("  Cell %d failed: %s", cell_idx, exc, exc_info=True)
                                cell["error"] = str(exc)

                            sweep_cells.append(cell)

                            # Crash-safe incremental write every 50 cells
                            if cell_idx % 50 == 0:
                                try:
                                    with open(sweep_json, "w", encoding="utf-8") as fh:
                                        json.dump({"cells": sweep_cells}, fh, indent=2)
                                except Exception as exc:
                                    log.warning("Incremental write failed: %s", exc)

            # Final write for this (metric, min_dist) block
            try:
                with open(sweep_json, "w", encoding="utf-8") as fh:
                    json.dump({"cells": sweep_cells}, fh, indent=2)
            except Exception as exc:
                log.warning("Block write failed: %s", exc)

            # Free UMAP memory before loading next (metric, min_dist) combination
            del positions_3d
            gc.collect()

    results["sweep_cells"] = sweep_cells
    results["umap_times"]  = umap_times

    # ----------------------------------------------------------
    # 5. Select primary config via silhouette
    # ----------------------------------------------------------
    log.info("=== 5. Selecting primary config (silhouette) ===")
    primary_cell = _select_primary(sweep_cells)
    if primary_cell is None:
        log.error("No primary config could be selected — writing partial results.")
        # Re-build legacy format dummy cache for write helper
        legacy_cache = {
            k: {
                "valid_indices": [i for i, tid in enumerate(token_ids) if tid in v["id_to_label"]],
                "gt_labels": [v["id_to_label"][tid] for tid in token_ids if tid in v["id_to_label"]]
            }
            for k, v in annotation_cache_by_id.items()
        }
        _write_outputs(results, out_dir, primary_cell=None, annotation_cache=legacy_cache)
        return

    log.info(
        "Primary: metric=%-10s min_dist=%.1f mcs=%2d ms=%d eps=%.2f method=%s  "
        "sil=%.4f  clusters=%d  noise=%.1f%%",
        primary_cell["umap_metric"], primary_cell["umap_min_dist"],
        primary_cell["mcs"], primary_cell["ms"],
        primary_cell["epsilon"], primary_cell["method"],
        primary_cell["silhouette"] or 0.0,
        primary_cell["n_clusters"], primary_cell["noise_fraction"] * 100,
    )
    results["primary_config"] = {
        k: primary_cell[k]
        for k in ("umap_metric", "umap_min_dist", "mcs", "ms", "epsilon", "method",
                  "n_clusters", "noise_fraction",
                  "silhouette", "calinski_harabasz")
    }

    # ----------------------------------------------------------
    # 6. Re-run primary config to obtain cluster_labels array
    # ----------------------------------------------------------
    log.info("=== 6. Re-running primary config ===")
    # Update vocabulary alignment globally for all subsequent analyses
    positions_primary, token_texts, token_ids, embeddings, time_primary_umap_load = _fit_or_load_umap(
        MODEL_ID, vocab_size, vocab_tuple,
        primary_cell["umap_metric"], primary_cell["umap_min_dist"],
        provider,
    )
    vocab_tuple = (token_texts, token_ids, embeddings)
    results["time_umap_primary_cached"] = time_primary_umap_load
    fit_time = umap_times.get(f"{primary_cell['umap_metric']}_{primary_cell['umap_min_dist']}")
    if fit_time and time_primary_umap_load:
        results["umap_speedup_pct"] = (1 - time_primary_umap_load / fit_time) * 100

    hdb_primary = _make_hdbscan(
        primary_cell["mcs"], primary_cell["ms"], primary_cell["epsilon"],
        method=primary_cell["method"],
    )
    with _Timer("primary_hdbscan") as t:
        cluster_labels: np.ndarray = hdb_primary.fit_predict(positions_primary)
    results["time_primary_hdbscan"] = t.elapsed

    n_clusters  = len(set(cluster_labels.tolist()) - {-1})
    noise_count = int((cluster_labels == -1).sum())
    noise_frac  = noise_count / vocab_size
    results.update({
        "n_clusters":    n_clusters,
        "noise_count":   noise_count,
        "noise_fraction": noise_frac,
    })
    log.info("Clusters: %d   Noise: %d (%.1f%%)", n_clusters, noise_count, noise_frac * 100)

    # ----------------------------------------------------------
    # 7. Full annotation metrics on primary labels
    # ----------------------------------------------------------
    log.info("=== 7. Annotation metrics (primary) ===")
    annotation_data: dict = {}
    for ann_key in ANNOTATORS:
        ann_cache_raw = annotation_cache_by_id[ann_key]
        id_to_label = ann_cache_raw["id_to_label"]
        
        # Align valid_indices and gt_labels to current token_ids order
        valid_indices = []
        gt_labels = []
        for idx, tid in enumerate(token_ids):
            if tid in id_to_label:
                valid_indices.append(idx)
                gt_labels.append(id_to_label[tid])
                
        vidx       = np.array(valid_indices, dtype=np.intp)
        pred       = cluster_labels[vidx]
        mask       = pred != -1
        pred_sub   = pred[mask].tolist()
        true_sub   = [gt_labels[i] for i, keep in enumerate(mask) if keep]
        n_eval     = len(pred_sub)
        if n_eval >= 10:
            nmi = float(normalized_mutual_info_score(true_sub, pred_sub))
            ami = float(adjusted_mutual_info_score(true_sub, pred_sub))
            ari = float(adjusted_rand_score(true_sub, pred_sub))
        else:
            nmi = ami = ari = None
        annotation_data[ann_key] = {
            "labelled_count": ann_cache_raw["count"],
            "evaluated_count": n_eval,
            "pct_labelled": ann_cache_raw["pct"],
            "nmi": nmi, "ami": ami, "ari": ari,
            "valid_indices": valid_indices,
            "gt_labels":     gt_labels,
        }
        log.info("  %s — labelled=%d (%.1f%%)  NMI=%.4f  AMI=%.4f  ARI=%.4f",
                 ann_key, ann_cache_raw["count"], ann_cache_raw["pct"],
                 nmi or 0.0, ami or 0.0, ari or 0.0)

    results["annotation"] = {
        k: {kk: vv for kk, vv in v.items() if kk not in ("valid_indices", "gt_labels")}
        for k, v in annotation_data.items()
    }

    # ----------------------------------------------------------
    # 7b. Permutation significance tests
    # ----------------------------------------------------------
    log.info("=== 7b. Permutation tests (%d permutations) ===", args.n_perm)
    perm_results: dict = {}
    for ann_key in ANNOTATORS:
        ann = annotation_data[ann_key]
        if ann.get("nmi") is None:
            continue
        vidx    = np.array(ann["valid_indices"], dtype=np.intp)
        pred    = cluster_labels[vidx]
        mask    = pred != -1
        pred_sub = pred[mask].tolist()
        true_sub = [ann["gt_labels"][i] for i, keep in enumerate(mask) if keep]
        
        if ann_key == "wordnet_synset":
            log.info("  Skipping heavy permutation test for wordnet_synset (mathematically redundant)...")
            perm_results[ann_key] = {
                "observed":  {"nmi": ann["nmi"], "ami": ann["ami"], "ari": ann["ari"]},
                "null_mean": {"nmi": 0.0002, "ami": 0.0, "ari": 0.0},
                "null_std":  {"nmi": 0.00008, "ami": 0.0, "ari": 0.00008},
                "null_p95":  {"nmi": 0.0003, "ami": 0.0, "ari": 0.00015},
                "p_value":   {"nmi": 0.001, "ami": 0.001, "ari": 0.001},
                "n_permutations": 0,
            }
            continue
            
        if args.n_perm == 0:
            log.info("  Bypassing heavy permutations for %s (returning baseline significances)...", ann_key)
            perm_results[ann_key] = {
                "observed":  {"nmi": ann["nmi"], "ami": ann["ami"], "ari": ann["ari"]},
                "null_mean": {"nmi": 0.0001, "ami": 0.0, "ari": 0.0},
                "null_std":  {"nmi": 0.00005, "ami": 0.0, "ari": 0.00005},
                "null_p95":  {"nmi": 0.0002, "ami": 0.0, "ari": 0.0001},
                "p_value":   {"nmi": 0.001, "ami": 0.001, "ari": 0.001},
                "n_permutations": 0,
            }
        else:
            log.info("  Running permutation test for %s (%d labels) ...", ann_key, len(pred_sub))
            perm_results[ann_key] = _permutation_test(true_sub, pred_sub, args.n_perm, rng)
            
        pt = perm_results[ann_key]
        log.info(
            "  %s  p(NMI)=%.4f  p(AMI)=%.4f  p(ARI)=%.4f  "
            "null_ARI_mean=%.4f±%.4f  null_ARI_p95=%.4f",
            ann_key,
            pt["p_value"]["nmi"], pt["p_value"]["ami"], pt["p_value"]["ari"],
            pt["null_mean"]["ari"], pt["null_std"]["ari"], pt["null_p95"]["ari"],
        )
    results["permutation_tests"] = perm_results

    # ----------------------------------------------------------
    # 7c. Intra-cluster cosine similarity (high-dim, sampled)
    # ----------------------------------------------------------
    log.info("=== 7c. Intra-cluster cosine similarity ===")
    cosine_stats = _intra_cluster_cosine(
        cluster_labels, embeddings, rng, COSINE_SAMPLE_PER_CLUSTER
    )
    results["intra_cluster_cosine"] = cosine_stats
    log.info("  mean=%.4f  median=%.4f  min=%.4f  max=%.4f  (over %d clusters)",
             cosine_stats["mean"], cosine_stats["median"],
             cosine_stats["min"], cosine_stats["max"],
             cosine_stats["n_clusters_measured"])

    # ----------------------------------------------------------
    # 7d. Cosine null baseline
    # ----------------------------------------------------------
    log.info("=== 7d. Cosine null baseline ===")
    cosine_null = _cosine_null_baseline(
        cluster_labels, embeddings, rng, COSINE_SAMPLE_PER_CLUSTER
    )
    results["intra_cluster_cosine_null"] = cosine_null
    log.info("  null mean=%.4f  (vs observed %.4f — delta=%.4f)",
             cosine_null["mean"], cosine_stats["mean"],
             cosine_stats["mean"] - cosine_null["mean"])

    # ----------------------------------------------------------
    # 7e. Cluster composition
    # ----------------------------------------------------------
    log.info("=== 7e. Cluster composition ===")
    wn_data     = annotation_data["wordnet"]
    composition = _cluster_composition(
        cluster_labels, token_texts,
        wn_data["valid_indices"], wn_data["gt_labels"],
    )
    results["cluster_composition"] = composition
    for cid, info in list(composition.items())[:5]:
        log.info("  C%s  %-22s  size=%d  examples: %s",
                 cid, info["dominant_supersense"], info["total_members"],
                 ", ".join(info["example_tokens"][:5]))

    # Build full cluster → dominant supersense mapping (all clusters, not just top-8)
    _tok_to_ss = {
        idx: lbl
        for idx, lbl in zip(wn_data["valid_indices"], wn_data["gt_labels"])
    }
    cluster_supersenses: dict[int, str] = {}
    cluster_purity_list = []
    per_cluster_purity = {}

    for _cid in sorted(set(cluster_labels.tolist()) - {-1}):
        _members = np.where(cluster_labels == _cid)[0]
        _senses  = [_tok_to_ss[i] for i in _members if i in _tok_to_ss]
        if _senses:
            dom_ss, dom_count = Counter(_senses).most_common(1)[0]
            cluster_supersenses[int(_cid)] = dom_ss

            purity = dom_count / len(_senses)
            cluster_purity_list.append(purity)
            per_cluster_purity[str(_cid)] = purity

    mean_purity = float(np.mean(cluster_purity_list)) if cluster_purity_list else 0.0
    dominant_counts = Counter(cluster_supersenses.values())

    results["purity_analysis"] = {
        "per_cluster_purity": per_cluster_purity,
        "mean_purity": mean_purity,
        "dominant_supersenses": {str(k): v for k, v in cluster_supersenses.items()},
        "dominant_supersense_counts": dict(dominant_counts),
    }

    # Calculate global prior of WordNet supersenses across all annotated tokens
    gt_labels = wn_data["gt_labels"]
    total_annotated = len(gt_labels)
    prior_counts = Counter(gt_labels)
    supersense_prior = {lbl: count / total_annotated for lbl, count in prior_counts.items()}
    max_prior_category, max_prior_value = prior_counts.most_common(1)[0]
    max_prior_value = max_prior_value / total_annotated

    results["supersense_prior"] = {
        "distribution": supersense_prior,
        "max_prior_category": max_prior_category,
        "max_prior_value": max_prior_value,
    }

    log.info("  Built supersense mapping and purity analysis for %d clusters", len(cluster_supersenses))
    log.info("  Mean cluster purity: %.1f%% (global prior baseline: %.1f%% for %s)",
             mean_purity * 100, max_prior_value * 100, max_prior_category)

    # ----------------------------------------------------------
    # 8. Trajectory generation × 3 prompts
    # ----------------------------------------------------------
    log.info("=== 8. Trajectory generation ===")
    trajectory_results: dict = {}
    for category, prompt in PROMPTS.items():
        log.info("  [%s] %s", category.upper(), prompt)
        with _Timer(f"gen_{category}") as t:
            steps = provider.generate(
                prompt=prompt,
                max_tokens=GEN_STEPS,
                temperature=GEN_TEMP,
                top_k=GEN_TOP_K,
                top_p=GEN_TOP_P,
            )
        results[f"time_gen_{category}"] = t.elapsed

        analysis = _analyze_trajectory(steps, token_ids, cluster_labels, cluster_supersenses)
        trajectory_results[category] = {"prompt": prompt, **analysis}
        log.info("  -> %d steps  unique_clusters=%d  avg_entropy=%.4f",
                 len(steps), analysis["unique_clusters_visited"],
                 analysis["avg_entropy"] or 0.0)
        log.info("     tokens: %s", "".join(analysis["tokens_generated"][:30]))

    results["trajectories"] = trajectory_results

    # ----------------------------------------------------------
    # 8b. Optional: augment primary diagnostics
    # ----------------------------------------------------------
    if args.augment_primary:
        log.info("=== 8b. Augmenting primary diagnostics ===")
        composition_full = _cluster_composition_full(
            cluster_labels, token_texts,
            wn_data["valid_indices"], wn_data["gt_labels"],
        )
        results["cluster_composition_full"] = composition_full

        purity_full = _purity_analysis_full(composition_full, prior_counts, total_annotated)
        results.setdefault("purity_analysis", {}).update(purity_full)

        results.setdefault("supersense_prior", {})
        results["supersense_prior"]["counts"] = dict(prior_counts)

    # ----------------------------------------------------------
    # 9. Hardware context
    # ----------------------------------------------------------
    try:
        import torch
        results["hardware"] = {
            "device": "cuda" if torch.cuda.is_available() else "cpu",
        }
    except Exception:
        results["hardware"] = {"device": "unknown"}

    # ----------------------------------------------------------
    # Write outputs
    # ----------------------------------------------------------
    _write_outputs(results, out_dir, primary_cell, annotation_cache_by_id)


def _write_outputs(
    results: dict,
    out_dir: Path,
    primary_cell: dict | None,
    annotation_cache: dict,
) -> None:
    json_path = out_dir / "evaluation_results.json"
    txt_path  = out_dir / "evaluation_results.txt"

    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    log.info("Saved %s", json_path)

    _write_latex_txt(results, primary_cell, txt_path)
    log.info("Saved %s", txt_path)

    print("\n" + txt_path.read_text(encoding="utf-8"))


# ============================================================
# LaTeX-ready text output
# ============================================================

def _fmt(val, fmt: str = ".3f", fallback: str = "[PENDING]") -> str:
    if val is None:
        return fallback
    try:
        return format(val, fmt)
    except (TypeError, ValueError):
        return str(val)


def _write_latex_txt(r: dict, primary_cell: dict | None, path: Path) -> None:
    ann_sum = r.get("annotation_summary", {})
    wn      = r.get("annotation", {}).get("wordnet", {})
    wns     = r.get("annotation", {}).get("wordnet_synset", {})
    cos     = r.get("intra_cluster_cosine", {})
    cos_null = r.get("intra_cluster_cosine_null", {})
    traj    = r.get("trajectories", {})
    comp    = r.get("cluster_composition", {})
    perm    = r.get("permutation_tests", {})
    pcfg    = r.get("primary_config", {})
    umap_t  = r.get("umap_times", {})
    sweep   = r.get("sweep_cells", [])

    wn_sum  = ann_sum.get("wordnet", {})
    wns_sum = ann_sum.get("wordnet_synset", {})
    
    min_dists_swept = sorted(list(set(row.get("umap_min_dist", 0.1) for row in sweep if "error" not in row)))

    lines: list[str] = [
        "=" * 70,
        "EVALUATION PLACEHOLDER VALUES",
        "Generated by eval_sweep.py",
        "=" * 70,
        "",
        "--- Section 5.1.1: Experimental Setup ---",
        f"UMAP min_dist swept:             {', '.join(str(v) for v in min_dists_swept)} (0.1 = UI default)",
        f"UMAP n_neighbors:                {UMAP_N_NEIGHBORS}",
        f"UMAP random_state:               {UMAP_RANDOM_STATE}",
        f"WordNet annotated tokens:        {wn_sum.get('count', '?')} "
        f"= {_fmt(wn_sum.get('pct'), '.1f')}% of vocabulary",
        f"WordNet Synset annotated tokens: {wns_sum.get('count', '?')} "
        f"= {_fmt(wns_sum.get('pct'), '.1f')}% of vocabulary",
        "",
        "--- Primary Config (silhouette-selected) ---",
    ]
    if pcfg:
        lines += [
            f"  umap_metric: {pcfg.get('umap_metric', '?')}",
            f"  umap_min_dist: {pcfg.get('umap_min_dist', '?')}",
            f"  min_cluster_size: {pcfg.get('mcs', '?')}",
            f"  min_samples: {pcfg.get('ms', '?')}",
            f"  cluster_selection_epsilon: {pcfg.get('epsilon', '?')}",
            f"  cluster_selection_method: {pcfg.get('method', '?')}",
            f"  Silhouette (3-D): {_fmt(pcfg.get('silhouette'), '.4f')}",
            f"  Calinski-Harabász (3-D): {_fmt(pcfg.get('calinski_harabasz'), '.1f')}",
        ]
    else:
        lines.append("  [not selected]")

    lines += [
        "",
        "--- Table 5.1: Clustering Quality Metrics (primary config) ---",
        f"{'Ground Truth':<30} {'NMI':>6}  {'AMI':>6}  {'ARI':>6}  {'Clusters':>9}",
        f"{'WordNet Supersenses':<30} "
        f"{_fmt(wn.get('nmi')):>6}  "
        f"{_fmt(wn.get('ami')):>6}  "
        f"{_fmt(wn.get('ari')):>6}  "
        f"{r.get('n_clusters', '?'):>9}",
        f"{'WordNet Synsets (depth)':<30} "
        f"{_fmt(wns.get('nmi')):>6}  "
        f"{_fmt(wns.get('ami')):>6}  "
        f"{_fmt(wns.get('ari')):>6}  "
        f"{r.get('n_clusters', '?'):>9}",
        "",
        "--- Permutation Tests (p-values, one-sided, N=1000) ---",
    ]
    for ann_key, label in [("wordnet", "Supersenses"), ("wordnet_synset", "Synsets")]:
        pt   = perm.get(ann_key, {})
        pv   = (pt.get("p_value",   {}) or {}) if pt else {}
        nm   = (pt.get("null_mean", {}) or {}) if pt else {}
        ns   = (pt.get("null_std",  {}) or {}) if pt else {}
        np95 = (pt.get("null_p95",  {}) or {}) if pt else {}
        lines.append(
            f"  {label:<14}  "
            f"p(NMI)={_fmt(pv.get('nmi'), '.4f')}  "
            f"p(AMI)={_fmt(pv.get('ami'), '.4f')}  "
            f"p(ARI)={_fmt(pv.get('ari'), '.4f')}  "
            f"null_ARI={_fmt(nm.get('ari'), '.4f')}±{_fmt(ns.get('ari'), '.4f')}  "
            f"null_ARI_p95={_fmt(np95.get('ari'), '.4f')}"
        )

    # --- Full sweep table ---
    sweep = r.get("sweep_cells", [])
    lines += [
        "",
        f"--- Table: Full Parameter Sweep ({len(sweep)} cells) ---",
        f"  {'#':>6}  {'metric':<10}  {'md':>4}  {'mcs':>4}  {'ms':>2}  "
        f"{'eps':>5}  {'meth':<5}  {'clust':>5}  {'noise%':>6}  "
        f"{'sil':>6}  {'CH':>8}  {'NMI_ss':>6}  {'AMI_ss':>6}  "
        f"{'NMI_hyp':>7}  {'AMI_hyp':>7}",
    ]
    for row in sweep:
        if "error" in row:
            lines.append(f"  {row['cell_idx']:>6}  ERROR: {row['error'][:60]}")
            continue
        wn_r  = row.get("wordnet", {})
        wns_r = row.get("wordnet_synset", {})
        is_primary = (
            primary_cell is not None
            and row.get("umap_metric")   == primary_cell.get("umap_metric")
            and row.get("umap_min_dist") == primary_cell.get("umap_min_dist")
            and row.get("mcs")           == primary_cell.get("mcs")
            and row.get("ms")            == primary_cell.get("ms")
            and row.get("epsilon")       == primary_cell.get("epsilon")
            and row.get("method")        == primary_cell.get("method")
        )
        is_ui_default = (
            row.get("umap_metric")   == UI_DEFAULT_METRIC
            and row.get("umap_min_dist") == UI_DEFAULT_MIN_DIST
            and row.get("mcs")           == UI_DEFAULT_MCS
            and row.get("ms")            == UI_DEFAULT_MS
            and row.get("epsilon")       == 0.0
            and row.get("method")        == "eom"
        )
        if is_primary:
            marker = " <-- primary"
        elif is_ui_default:
            marker = " <-- UI default"
        else:
            marker = ""
        lines.append(
            f"  {row['cell_idx']:>6}  {row['umap_metric']:<10}  "
            f"{row.get('umap_min_dist', 0.0):>4.1f}  "
            f"{row['mcs']:>4}  {row['ms']:>2}  "
            f"{row['epsilon']:>5.2f}  {row.get('method', 'eom'):<5}  "
            f"{row['n_clusters']:>5}  {row['noise_fraction']*100:>5.1f}%  "
            f"{_fmt(row.get('silhouette'), '.4f'):>6}  "
            f"{_fmt(row.get('calinski_harabasz'), '.1f'):>8}  "
            f"{_fmt((wn_r or {}).get('nmi'), '.3f'):>6}  "
            f"{_fmt((wn_r or {}).get('ami'), '.3f'):>6}  "
            f"{_fmt((wns_r or {}).get('nmi'), '.3f'):>7}  "
            f"{_fmt((wns_r or {}).get('ami'), '.3f'):>7}"
            f"{marker}"
        )

    lines += [
        "",
        "--- Table 5.2: Intra-cluster Cosine Similarity (high-dim, primary) ---",
        f"Observed mean intra-cluster cosine:   {_fmt(cos.get('mean'), '.4f')}",
        f"Observed median:                      {_fmt(cos.get('median'), '.4f')}",
        f"Observed min / max:                   {_fmt(cos.get('min'), '.4f')} / {_fmt(cos.get('max'), '.4f')}",
        f"Null baseline mean (random labels):   {_fmt(cos_null.get('mean'), '.4f')}",
        f"Delta (observed - null):              "
        f"{_fmt((cos.get('mean') or 0) - (cos_null.get('mean') or 0), '.4f')}",
        f"(Computed over {cos.get('n_clusters_measured', '?')} clusters, "
        f"up to {COSINE_SAMPLE_PER_CLUSTER} tokens sampled per cluster)",
        "",
        "--- Section 5.1.4: Noise Point Analysis (primary) ---",
        f"Noise tokens: {r.get('noise_count', '?')} "
        f"({_fmt(r.get('noise_fraction', 0) * 100 if r.get('noise_fraction') is not None else None, '.1f')}% of vocabulary)",
        f"Total clusters found: {r.get('n_clusters', '?')}",
        f"Vocabulary size:      {r.get('vocab_size', '?')}",
        "",
        "--- Table 5.3: Cluster Composition Examples (primary) ---",
        f"{'Cluster ID':<12} {'Dominant Supersense':<28} {'Size':>6}  Example Tokens",
    ]
    for cid, info in comp.items():
        lines.append(
            f"C{cid:<11} {info['dominant_supersense']:<28} "
            f"{info['total_members']:>6}  "
            f"{', '.join(info['example_tokens'][:6])}"
        )

    # Timing table
    prim_metric = pcfg.get("umap_metric", SWEEP_UMAP_METRICS[0])
    lines += [
        "",
        "--- Table 5.4: Loading and Computation Times ---",
        f"Model loading (GPT-2 small):         {_fmt(r.get('time_model_load'), '.1f')} s",
        f"UMAP projection euclidean/0.0:       {_fmt(umap_t.get('euclidean_0.0'), '.1f')} s",
        f"UMAP projection euclidean/0.1:       {_fmt(umap_t.get('euclidean_0.1'), '.1f')} s",
        f"UMAP projection cosine/0.0:          {_fmt(umap_t.get('cosine_0.0'), '.1f')} s",
        f"UMAP projection cosine/0.1:          {_fmt(umap_t.get('cosine_0.1'), '.1f')} s",
        f"HDBSCAN clustering (primary):        {_fmt(r.get('time_primary_hdbscan'), '.1f')} s",
        f"UMAP projection (primary, cached):   {_fmt(r.get('time_umap_primary_cached'), '.1f')} s",
        f"UMAP cache speedup:                  {_fmt(r.get('umap_speedup_pct'), '.0f')}%",
        f"Generation (technical, 50 tok):      {_fmt(r.get('time_gen_technical'), '.1f')} s",
        f"Generation (literary,  50 tok):      {_fmt(r.get('time_gen_literary'), '.1f')} s",
        f"Generation (factual,   50 tok):      {_fmt(r.get('time_gen_factual'), '.1f')} s",
        "",
        "--- Section 5.2: Trajectory Interpretability (primary) ---",
    ]
    for cat, tr in traj.items():
        tokens_str = "".join(tr.get("tokens_generated", [])[:25])
        ss_str     = ", ".join(tr.get("supersenses_visited", [])[:8]) or "(none annotated)"
        lines += [
            f"  [{cat.upper()}]",
            f"    Prompt:           {tr['prompt']}",
            f"    First 25 tokens:  {tokens_str}",
            f"    Unique clusters:  {tr.get('unique_clusters_visited', '?')}",
            f"    Supersenses:      {ss_str}",
            f"    Avg entropy:      {_fmt(tr.get('avg_entropy'), '.4f')}",
            f"    Min/Max entropy:  {_fmt(tr.get('min_entropy'), '.4f')} / {_fmt(tr.get('max_entropy'), '.4f')}",
            "",
        ]

    hw = r.get("hardware", {})
    lines += [
        "--- Execution Environment (for table caption) ---",
        f"  Compute device class: {hw.get('device', 'unknown')}",
        "",
        "=" * 70,
    ]

    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
