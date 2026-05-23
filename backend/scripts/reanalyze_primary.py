"""
Targeted reanalysis of the primary HDBSCAN config from chapter5_results.json.

Adds four fields that eval_chapter5_reduced.py discarded:
  1. supersense_prior      — Counter of all labeled tokens' supersenses
  2. cluster_composition_full — all clusters (not just top-8), sorted by total_members desc
  3. intra_cluster_cosine["per_cluster"] — per-cluster mean cosine list (histogram data)
  4. purity_analysis       — per-cluster purity vs global prior, aggregate stats

Does NOT rerun the 1008-cell sweep. Merges into chapter5_results.json in-place.

Usage (inside Docker container):
    docker-compose exec -T backend-gpu python scripts/reanalyze_primary.py
"""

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

from services.annotation_providers.registry import AnnotationRegistry
from services.projection.umap import UMAPProjection
from services.providers.huggingface import HuggingFaceProvider
from sklearn.cluster import HDBSCAN as _SklearnHDBSCAN
from sklearn.metrics.pairwise import cosine_similarity as pairwise_cosine

try:
    import hdbscan as _hdbscan_lib
except ImportError:
    _hdbscan_lib = None

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger(__name__)

SCRIPT_DIR = Path(__file__).parent
RESULTS_JSON = SCRIPT_DIR / "chapter5_results.json"

MODEL_ID          = "gpt2"
UMAP_N_COMPONENTS = 3
UMAP_N_NEIGHBORS  = 15
UMAP_RANDOM_STATE = 123
COSINE_SAMPLE_PER_CLUSTER = 40
RNG_SEED = 42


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


def _make_hdbscan(mcs: int, ms: int, epsilon: float, method: str):
    if epsilon > 0.0 and _hdbscan_lib is not None:
        return _hdbscan_lib.HDBSCAN(
            min_cluster_size=mcs,
            min_samples=ms,
            cluster_selection_epsilon=float(epsilon),
            cluster_selection_method=method,
            allow_single_cluster=True,
            metric="euclidean",
        )
    if epsilon > 0.0:
        log.warning("epsilon=%.3f but standalone hdbscan not installed — falling back to 0.0", epsilon)
    return _SklearnHDBSCAN(
        min_cluster_size=mcs,
        min_samples=ms,
        cluster_selection_epsilon=epsilon if _hdbscan_lib is not None else 0.0,
        cluster_selection_method=method,
        allow_single_cluster=True,
        store_centers="centroid",
    )


def _intra_cluster_cosine_full(
    cluster_labels: np.ndarray,
    embeddings: np.ndarray,
    rng: np.random.Generator,
    sample_n: int,
) -> dict:
    """Mean pairwise cosine per cluster — returns aggregate stats AND per-cluster list."""
    per_cluster: list[float] = []
    for cid in sorted(set(cluster_labels.tolist()) - {-1}):
        indices = np.where(cluster_labels == cid)[0]
        k = min(sample_n, len(indices))
        if k < 2:
            continue
        sample_idx = rng.choice(indices, size=k, replace=False)
        vecs = embeddings[sample_idx]
        sim = pairwise_cosine(vecs)
        n = len(sample_idx)
        upper = sim[np.triu_indices(n, k=1)]
        per_cluster.append(float(upper.mean()))

    arr = np.array(per_cluster)
    return {
        "mean":                float(arr.mean()),
        "median":              float(np.median(arr)),
        "min":                 float(arr.min()),
        "max":                 float(arr.max()),
        "n_clusters_measured": len(arr),
        "per_cluster":         per_cluster,  # full distribution for histogram
    }


def _cluster_composition_full(
    cluster_labels: np.ndarray,
    token_texts: list[str],
    wn_valid_indices: list[int],
    wn_gt_labels: list[str],
) -> dict:
    """Full cluster composition — all clusters, sorted by total_members descending."""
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

    sorted_items = sorted(cluster_info.items(), key=lambda x: x[1]["total_members"], reverse=True)
    return {str(cid): info for cid, info in sorted_items}


def _purity_analysis(
    composition_full: dict,
    supersense_prior: dict,
    total_labeled: int,
) -> dict:
    """Aggregate purity statistics compared against global supersense prior."""
    prior = {k: v / total_labeled for k, v in supersense_prior.items()}

    purities: list[float] = []
    above_prior: list[bool] = []

    for info in composition_full.values():
        dom_ss = info["dominant_supersense"]
        purity = info["purity"]
        chance  = prior.get(dom_ss, 0.0)
        purities.append(purity)
        above_prior.append(purity > chance)

    arr = np.array(purities)
    n_above = int(sum(above_prior))
    return {
        "n_clusters_with_annotations":   len(purities),
        "mean_purity":                   float(arr.mean()),
        "median_purity":                 float(np.median(arr)),
        "min_purity":                    float(arr.min()),
        "max_purity":                    float(arr.max()),
        "n_clusters_above_prior":        n_above,
        "pct_clusters_above_prior":      round(n_above / len(purities) * 100, 1) if purities else 0.0,
        "dominant_supersense_in_vocab":  Counter(
            info["dominant_supersense"] for info in composition_full.values()
        ).most_common(10),
        "prior": {k: round(v, 4) for k, v in sorted(prior.items(), key=lambda x: -x[1])[:15]},
    }


def main() -> None:
    rng = np.random.default_rng(RNG_SEED)

    # ----------------------------------------------------------
    # Load existing results
    # ----------------------------------------------------------
    log.info("Loading %s", RESULTS_JSON)
    with open(RESULTS_JSON, encoding="utf-8") as fh:
        results = json.load(fh)

    pcfg = results["primary_config"]
    log.info(
        "Primary config: metric=%s min_dist=%.1f mcs=%d ms=%d eps=%.2f method=%s",
        pcfg["umap_metric"], pcfg["umap_min_dist"],
        pcfg["mcs"], pcfg["ms"], pcfg["epsilon"], pcfg["method"],
    )

    # ----------------------------------------------------------
    # 1. Load model + vocab embeddings
    # ----------------------------------------------------------
    log.info("=== 1. Loading GPT-2 ===")
    provider = HuggingFaceProvider()
    with _Timer("model_load"):
        provider.load_model(MODEL_ID)

    log.info("=== 2. Extracting vocabulary embeddings ===")
    with _Timer("vocab_embed"):
        token_texts, token_ids, embeddings = provider.get_vocab_embeddings_numpy()
    vocab_size = len(token_texts)
    log.info("Vocab: %d tokens, dim: %d", vocab_size, embeddings.shape[1])

    # ----------------------------------------------------------
    # 2. Annotate to get gt_labels and compute supersense prior
    # ----------------------------------------------------------
    log.info("=== 3. Annotating vocabulary (wordnet) ===")
    ann = AnnotationRegistry.create("wordnet")
    with _Timer("annotation"):
        valid_indices, gt_labels = ann.annotate(token_texts)

    supersense_prior = dict(Counter(gt_labels))
    total_labeled = len(gt_labels)
    log.info(
        "Labeled %d tokens (%.1f%%). Supersense prior (top-5): %s",
        total_labeled,
        total_labeled / vocab_size * 100,
        Counter(gt_labels).most_common(5),
    )

    # ----------------------------------------------------------
    # 3. Load cached UMAP (no refit)
    # ----------------------------------------------------------
    log.info("=== 4. Loading cached UMAP (%s/%.1f) ===", pcfg["umap_metric"], pcfg["umap_min_dist"])
    proj = UMAPProjection(
        n_components=UMAP_N_COMPONENTS,
        n_neighbors=UMAP_N_NEIGHBORS,
        min_dist=pcfg["umap_min_dist"],
        metric=pcfg["umap_metric"],
        random_state=UMAP_RANDOM_STATE,
    )
    # Match routes.py cache_key exactly — only the 3 visible params (metric,
    # min_dist, n_neighbors). n_components and random_state are hidden in the UI.
    params = sorted([
        ("metric",       pcfg["umap_metric"]),
        ("min_dist",     pcfg["umap_min_dist"]),
        ("n_neighbors",  UMAP_N_NEIGHBORS),
    ])
    cache_key = ":".join(
        [MODEL_ID, str(vocab_size), "input_embeddings", "umap"]
        + [f"{k}={v}" for k, v in params]
    )
    with _Timer("umap_load"):
        if proj.is_fitted(cache_key):
            proj.load(cache_key)
            positions_3d = proj.get_positions()
            log.info("UMAP loaded from cache — %d points", len(positions_3d))
        else:
            log.warning("UMAP not cached — fitting from scratch (several minutes)")
            proj.fit(embeddings, cache_key, token_ids=np.array(token_ids, dtype=np.int64))
            positions_3d = proj.get_positions()

    # ----------------------------------------------------------
    # 4. Rerun primary HDBSCAN
    # ----------------------------------------------------------
    log.info("=== 5. Rerunning primary HDBSCAN ===")
    hdb = _make_hdbscan(pcfg["mcs"], pcfg["ms"], pcfg["epsilon"], pcfg["method"])
    with _Timer("primary_hdbscan"):
        cluster_labels: np.ndarray = hdb.fit_predict(positions_3d)

    n_clusters = len(set(cluster_labels.tolist()) - {-1})
    noise_frac = float((cluster_labels == -1).sum()) / vocab_size
    log.info("Clusters: %d   Noise: %.1f%%", n_clusters, noise_frac * 100)
    assert n_clusters == results.get("n_clusters", n_clusters), (
        f"Cluster count mismatch: got {n_clusters}, expected {results.get('n_clusters')} — "
        "primary HDBSCAN is non-deterministic? Check sklearn/hdbscan version."
    )

    # Free UMAP positions — cosine runs in 768-d space
    del positions_3d
    gc.collect()

    # ----------------------------------------------------------
    # 5. Supersense prior
    # ----------------------------------------------------------
    log.info("=== 6. Supersense prior ===")
    prior_top = Counter(gt_labels).most_common(5)
    log.info("  Top-5 supersenses: %s", prior_top)

    # ----------------------------------------------------------
    # 6. Full cluster composition (all clusters)
    # ----------------------------------------------------------
    log.info("=== 7. Full cluster composition (%d clusters) ===", n_clusters)
    with _Timer("cluster_composition_full"):
        composition_full = _cluster_composition_full(
            cluster_labels, token_texts, list(valid_indices), list(gt_labels)
        )
    log.info("  Recorded %d clusters with WordNet annotations", len(composition_full))

    # ----------------------------------------------------------
    # 7. Purity analysis vs prior
    # ----------------------------------------------------------
    log.info("=== 8. Purity analysis vs prior ===")
    purity_analysis = _purity_analysis(composition_full, supersense_prior, total_labeled)
    log.info(
        "  Mean purity: %.4f   Clusters above prior: %d / %d (%.1f%%)",
        purity_analysis["mean_purity"],
        purity_analysis["n_clusters_above_prior"],
        purity_analysis["n_clusters_with_annotations"],
        purity_analysis["pct_clusters_above_prior"],
    )

    # ----------------------------------------------------------
    # 8. Per-cluster cosine distribution
    # ----------------------------------------------------------
    log.info("=== 9. Per-cluster cosine distribution ===")
    with _Timer("intra_cluster_cosine_full"):
        cosine_full = _intra_cluster_cosine_full(cluster_labels, embeddings, rng, COSINE_SAMPLE_PER_CLUSTER)
    log.info(
        "  mean=%.4f  median=%.4f  min=%.4f  max=%.4f  (%d clusters)",
        cosine_full["mean"], cosine_full["median"],
        cosine_full["min"], cosine_full["max"],
        cosine_full["n_clusters_measured"],
    )

    # ----------------------------------------------------------
    # 9. Merge into JSON and write
    # ----------------------------------------------------------
    log.info("=== 10. Merging and writing ===")
    results["supersense_prior"]        = supersense_prior
    results["cluster_composition_full"] = composition_full
    results["purity_analysis"]          = purity_analysis
    results["intra_cluster_cosine"]     = cosine_full  # adds per_cluster key

    with open(RESULTS_JSON, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    log.info("Saved %s", RESULTS_JSON)

    # Print summary
    print("\n" + "=" * 60)
    print("REANALYSIS COMPLETE")
    print("=" * 60)
    print(f"Clusters with annotations: {purity_analysis['n_clusters_with_annotations']}")
    print(f"Mean cluster purity:       {purity_analysis['mean_purity']:.4f}")
    print(f"Clusters above prior:      {purity_analysis['n_clusters_above_prior']} "
          f"/ {purity_analysis['n_clusters_with_annotations']} "
          f"({purity_analysis['pct_clusters_above_prior']}%)")
    print(f"\nSupersense prior (top-10 in labeled vocab):")
    total = sum(supersense_prior.values())
    for ss, cnt in Counter(supersense_prior).most_common(10):
        print(f"  {ss:<30} {cnt:>6}  ({cnt/total*100:.1f}%)")
    print(f"\nIntra-cluster cosine: mean={cosine_full['mean']:.4f}  "
          f"median={cosine_full['median']:.4f}  "
          f"({cosine_full['n_clusters_measured']} clusters measured)")
    print("=" * 60)


if __name__ == "__main__":
    main()
