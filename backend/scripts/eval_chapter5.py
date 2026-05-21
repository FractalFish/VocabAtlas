"""
Chapter 5 evaluation data collector for VocabAtlas thesis.

Runs the full UMAP+HDBSCAN+annotation+generation pipeline and
writes two output files to the same directory as this script:

  chapter5_results.json   machine-readable numbers
  chapter5_results.txt    LaTeX-paste-ready values for every [PLACEHOLDER]

Usage (inside the Docker container):
    docker-compose exec -T backend-gpu python scripts/eval_chapter5.py

Requires the HuggingFace provider + GPT-2 weights in the model cache.
"""

import json
import logging
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

# Add backend root to sys.path so services can be imported directly.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from services.annotation_providers.registry import AnnotationRegistry
from services.providers.huggingface import HuggingFaceProvider
from services.vocabulary_umap import VocabularyUMAPService
from sklearn.cluster import HDBSCAN
from sklearn.metrics import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    normalized_mutual_info_score,
)
from sklearn.metrics.pairwise import cosine_similarity as pairwise_cosine

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger(__name__)

# ============================================================
# Evaluation configuration — must match thesis Section 5.1.1
# ============================================================
MODEL_ID = "gpt2"
UMAP_N_COMPONENTS = 3
UMAP_N_NEIGHBORS = 15
UMAP_MIN_DIST = 0.1
UMAP_RANDOM_STATE = 55          # primary seed reported in thesis

HDBSCAN_MIN_CLUSTER_SIZE = 5
HDBSCAN_MIN_SAMPLES = 1

# Parameter sensitivity sweep — HDBSCAN only (UMAP projection reused from cache).
# Includes the primary config (5, 1) so the sweep table is self-contained for the thesis.
HDBSCAN_SWEEP_CONFIGS = [
    {"min_cluster_size": mcs, "min_samples": ms}
    for mcs in [5, 10, 20, 50]
    for ms in [1, 5]
]

ANNOTATORS = ["wordnet", "wordnet_synset"]

PROMPTS = {
    "technical": "Implement a recursive function to calculate factorial",
    "literary":  "The old lighthouse stood against the storm, its beam",
    "factual":   "The capital of France is",
}
GEN_STEPS = 50
GEN_TEMP = 1.0   # provider always picks greedily; 0.0 would divide by zero at logits/T
GEN_TOP_K = 50
GEN_TOP_P = 1.0

# Tokens sampled per cluster for intra-cluster cosine (manageable without OOM)
COSINE_SAMPLE_PER_CLUSTER = 40

# Number of label permutations for significance testing
N_PERMUTATIONS = 1000


# ============================================================
# Helpers
# ============================================================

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


def _compute_annotation_metrics(
    cluster_labels: np.ndarray,
    token_texts: list[str],
    annotator_key: str,
) -> dict:
    """Annotate tokens and compute NMI/AMI/ARI against cluster assignments."""
    ann = AnnotationRegistry.create(annotator_key)
    valid_indices, gt_labels = ann.annotate(token_texts)

    valid_indices_arr = np.array(valid_indices, dtype=np.intp)
    pred_at_valid = cluster_labels[valid_indices_arr]

    # Exclude noise from metric computation (consistent with routes.py logic)
    non_noise = pred_at_valid != -1
    pred_sub = pred_at_valid[non_noise].tolist()
    true_sub = [gt_labels[i] for i, keep in enumerate(non_noise) if keep]

    n_labelled = len(valid_indices)
    n_evaluated = int(non_noise.sum())

    nmi = ami = ari = None
    if n_evaluated >= 10:
        nmi = float(normalized_mutual_info_score(true_sub, pred_sub))
        ami = float(adjusted_mutual_info_score(true_sub, pred_sub))
        ari = float(adjusted_rand_score(true_sub, pred_sub))

    return {
        "labelled_count": n_labelled,
        "evaluated_count": n_evaluated,
        "pct_labelled": n_labelled / len(token_texts) * 100,
        "nmi": nmi,
        "ami": ami,
        "ari": ari,
        "valid_indices": valid_indices,
        "gt_labels": gt_labels,
    }


def _permutation_test(
    true_labels: list,
    pred_labels: list,
    n_perm: int,
    rng: np.random.Generator,
) -> dict:
    """
    Shuffle cluster assignments n_perm times and recompute NMI/AMI/ARI each time.
    Returns observed values, null distribution statistics, and one-sided p-values
    (fraction of permutations that equal or exceed the observed value).
    """
    pred_arr = np.array(pred_labels)
    true_arr = np.array(true_labels)

    obs_nmi = float(normalized_mutual_info_score(true_arr, pred_arr))
    obs_ami = float(adjusted_mutual_info_score(true_arr, pred_arr))
    obs_ari = float(adjusted_rand_score(true_arr, pred_arr))

    perm_nmi: list[float] = []
    perm_ami: list[float] = []
    perm_ari: list[float] = []

    for _ in range(n_perm):
        shuffled = rng.permutation(pred_arr)
        perm_nmi.append(float(normalized_mutual_info_score(true_arr, shuffled)))
        perm_ami.append(float(adjusted_mutual_info_score(true_arr, shuffled)))
        perm_ari.append(float(adjusted_rand_score(true_arr, shuffled)))

    nmi_arr = np.array(perm_nmi)
    ami_arr = np.array(perm_ami)
    ari_arr = np.array(perm_ari)

    # Use (count + 1) / (n_perm + 1) — the standard conservative formula that
    # avoids reporting p = 0.000 and is more defensible in academic writing.
    return {
        "observed":   {"nmi": obs_nmi, "ami": obs_ami, "ari": obs_ari},
        "null_mean":  {"nmi": float(nmi_arr.mean()), "ami": float(ami_arr.mean()), "ari": float(ari_arr.mean())},
        "null_std":   {"nmi": float(nmi_arr.std()),  "ami": float(ami_arr.std()),  "ari": float(ari_arr.std())},
        "null_p95":   {"nmi": float(np.percentile(nmi_arr, 95)), "ami": float(np.percentile(ami_arr, 95)), "ari": float(np.percentile(ari_arr, 95))},
        "p_value":    {
            "nmi": float((np.sum(nmi_arr >= obs_nmi) + 1) / (n_perm + 1)),
            "ami": float((np.sum(ami_arr >= obs_ami) + 1) / (n_perm + 1)),
            "ari": float((np.sum(ari_arr >= obs_ari) + 1) / (n_perm + 1)),
        },
        "n_permutations": n_perm,
    }


def _intra_cluster_cosine(
    cluster_labels: np.ndarray,
    embeddings: np.ndarray,
    rng: np.random.Generator,
    sample_n: int,
) -> dict:
    """Mean pairwise cosine similarity per cluster, sampled, in high-dim space."""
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
        "mean":   float(arr.mean()),
        "median": float(np.median(arr)),
        "min":    float(arr.min()),
        "max":    float(arr.max()),
        "n_clusters_measured": len(arr),
    }


def _cosine_null_baseline(
    cluster_labels: np.ndarray,
    embeddings: np.ndarray,
    rng: np.random.Generator,
    sample_n: int,
) -> dict:
    """
    Compute intra-cluster cosine similarity under a random null model.
    Cluster labels for non-noise tokens are randomly permuted, preserving
    the same cluster-size distribution while destroying semantic structure.
    Returns the same statistics as _intra_cluster_cosine for comparison.
    """
    null_labels = cluster_labels.copy()
    non_noise_mask = cluster_labels != -1
    null_labels[non_noise_mask] = rng.permutation(cluster_labels[non_noise_mask])
    return _intra_cluster_cosine(null_labels, embeddings, rng, sample_n)


def _metrics_from_precomputed(
    cluster_labels: np.ndarray,
    valid_indices: list[int],
    gt_labels: list[str],
    vocab_size: int,
) -> dict:
    """
    Compute NMI/AMI given pre-annotated token indices + labels.
    Avoids re-running the WordNet annotator for every sweep config.
    """
    valid_indices_arr = np.array(valid_indices, dtype=np.intp)
    pred_at_valid = cluster_labels[valid_indices_arr]
    non_noise = pred_at_valid != -1
    pred_sub = pred_at_valid[non_noise].tolist()
    true_sub = [gt_labels[i] for i, keep in enumerate(non_noise) if keep]
    if len(pred_sub) < 10:
        return {"nmi": None, "ami": None}
    return {
        "nmi": float(normalized_mutual_info_score(true_sub, pred_sub)),
        "ami": float(adjusted_mutual_info_score(true_sub, pred_sub)),
    }


def _hdbscan_sweep(
    positions_3d: np.ndarray,
    annotation_cache: dict,   # {ann_key: {"valid_indices": [...], "gt_labels": [...]}}
    vocab_size: int,
    configs: list[dict],
) -> list[dict]:
    """
    Run HDBSCAN with each parameter configuration on the fixed UMAP projection
    and compute NMI/AMI for both annotators.  Annotation data is passed in
    pre-computed to avoid re-running WordNet for every config.
    ARI is omitted — dominated by cluster-count fragmentation at all configs.
    """
    rows: list[dict] = []
    for cfg in configs:
        mcs = cfg["min_cluster_size"]
        ms  = cfg["min_samples"]
        hdb = HDBSCAN(
            min_cluster_size=mcs,
            min_samples=ms,
            cluster_selection_method="eom",
            allow_single_cluster=True,
        )
        labels: np.ndarray = hdb.fit_predict(positions_3d)
        n_clusters = len(set(labels.tolist()) - {-1})
        noise_frac  = float((labels == -1).sum()) / vocab_size

        row: dict = {
            "min_cluster_size": mcs,
            "min_samples": ms,
            "n_clusters": n_clusters,
            "noise_fraction": noise_frac,
        }
        for ann_key, ann_data in annotation_cache.items():
            row[ann_key] = _metrics_from_precomputed(
                labels,
                ann_data["valid_indices"],
                ann_data["gt_labels"],
                vocab_size,
            )
        rows.append(row)
        log.info(
            "  mcs=%2d ms=%d  clusters=%4d  noise=%.1f%%  "
            "NMI_wn=%.3f  AMI_wn=%.3f  NMI_wns=%.3f  AMI_wns=%.3f",
            mcs, ms, n_clusters, noise_frac * 100,
            (row.get("wordnet") or {}).get("nmi") or 0.0,
            (row.get("wordnet") or {}).get("ami") or 0.0,
            (row.get("wordnet_synset") or {}).get("nmi") or 0.0,
            (row.get("wordnet_synset") or {}).get("ami") or 0.0,
        )
    return rows


def _cluster_composition(
    cluster_labels: np.ndarray,
    token_texts: list[str],
    wn_valid_indices: list[int],
    wn_gt_labels: list[str],
    top_n: int = 8,
) -> dict:
    """Return top_n clusters (by annotated member count), with dominant WN supersense."""
    tok_to_supersense: dict[int, str] = {
        idx: label for idx, label in zip(wn_valid_indices, wn_gt_labels)
    }

    cluster_info: dict[int, dict] = {}
    for cid in sorted(set(cluster_labels.tolist()) - {-1}):
        members = np.where(cluster_labels == cid)[0]
        supersenses = [tok_to_supersense[i] for i in members if i in tok_to_supersense]
        if not supersenses:
            continue
        dominant_ss, dominant_count = Counter(supersenses).most_common(1)[0]
        examples = [
            token_texts[i].lstrip("Ġ▁").lstrip("##").strip()
            for i in members[:100]
            if len(token_texts[i].lstrip("Ġ▁").lstrip("##").strip()) >= 2
        ][:8]
        cluster_info[int(cid)] = {
            "dominant_supersense": dominant_ss,
            "dominant_count": int(dominant_count),
            "total_members": int(len(members)),
            "annotated_members": len(supersenses),
            "example_tokens": examples,
        }

    top = sorted(cluster_info.items(), key=lambda x: x[1]["annotated_members"], reverse=True)[:top_n]
    return {str(cid): info for cid, info in top}


def _analyze_trajectory(
    steps: list,
    token_ids: list[int],
    cluster_labels: np.ndarray,
    cluster_compositions: dict,
) -> dict:
    """Map trajectory steps to cluster IDs and summarize cluster sequence."""
    tok_id_to_idx = {tid: i for i, tid in enumerate(token_ids)}

    step_cluster_ids: list[int] = []
    for step in steps:
        idx = tok_id_to_idx.get(step.token.id)
        step_cluster_ids.append(int(cluster_labels[idx]) if idx is not None else -1)

    unique_visited = sorted(set(step_cluster_ids) - {-1})
    supersenses_visited: list[str] = []
    for cid in unique_visited:
        info = cluster_compositions.get(str(cid))
        if info:
            ss = info["dominant_supersense"]
            if ss not in supersenses_visited:
                supersenses_visited.append(ss)

    entropies = [s.entropy for s in steps if s.entropy is not None]

    return {
        "tokens_generated": [s.token.text for s in steps],
        "step_cluster_ids": step_cluster_ids,
        "unique_clusters_visited": len(unique_visited),
        "supersenses_visited": supersenses_visited,
        "avg_entropy": float(np.mean(entropies)) if entropies else None,
        "min_entropy": float(min(entropies)) if entropies else None,
        "max_entropy": float(max(entropies)) if entropies else None,
    }


# ============================================================
# Main pipeline
# ============================================================

def main() -> None:
    results: dict = {}
    rng = np.random.default_rng(42)

    # ----------------------------------------------------------
    # 1. Load model
    # ----------------------------------------------------------
    log.info("=== 1. Loading GPT-2 ===")
    provider = HuggingFaceProvider()
    with _Timer("model_load") as t:
        provider.load_model(MODEL_ID)
    results["time_model_load"] = t.elapsed

    # ----------------------------------------------------------
    # 2. Extract vocabulary embeddings (input embeddings, float32)
    # ----------------------------------------------------------
    log.info("=== 2. Extracting vocabulary embeddings ===")
    with _Timer("vocab_embed") as t:
        token_texts, token_ids, embeddings = provider.get_vocab_embeddings_numpy()
    vocab_size = len(token_texts)
    embed_dim = embeddings.shape[1]
    results["vocab_size"] = vocab_size
    results["embed_dim"] = embed_dim
    results["time_vocab_embed"] = t.elapsed
    log.info("Vocab: %d tokens, dim: %d", vocab_size, embed_dim)

    # ----------------------------------------------------------
    # 3. UMAP — primary seed (forces refit if not cached)
    # ----------------------------------------------------------
    log.info("=== 3. UMAP primary seed (%d) ===", UMAP_RANDOM_STATE)
    umap_svc = VocabularyUMAPService(
        n_components=UMAP_N_COMPONENTS,
        n_neighbors=UMAP_N_NEIGHBORS,
        min_dist=UMAP_MIN_DIST,
        random_state=UMAP_RANDOM_STATE,
    )
    vocab_tuple = (token_texts, token_ids, embeddings)
    if umap_svc.is_fitted(MODEL_ID, vocab_size):
        with _Timer("umap_first") as t:
            cache = umap_svc.load(MODEL_ID, vocab_size)
        log.info("UMAP loaded from cache (skipping refit)")
    else:
        with _Timer("umap_first") as t:
            cache = umap_svc.fit(vocab_tuple, model_name=MODEL_ID)
        log.info("UMAP fitted and cached to disk")
    positions_3d = cache.positions_3d
    results["time_umap_first"] = t.elapsed

    # ----------------------------------------------------------
    # 4. UMAP — cached load (new service instance, disk cache only)
    # ----------------------------------------------------------
    log.info("=== 4. UMAP cached load ===")
    umap_svc_cached = VocabularyUMAPService(
        n_components=UMAP_N_COMPONENTS,
        n_neighbors=UMAP_N_NEIGHBORS,
        min_dist=UMAP_MIN_DIST,
        random_state=UMAP_RANDOM_STATE,
    )
    with _Timer("umap_cached") as t:
        cache_from_disk = umap_svc_cached.load(MODEL_ID, vocab_size)
    if cache_from_disk is None:
        log.warning("Cache load returned None — disk cache may be missing.")
        results["time_umap_cached"] = None
        results["umap_speedup_pct"] = None
    else:
        results["time_umap_cached"] = t.elapsed
        results["umap_speedup_pct"] = (
            (1 - t.elapsed / results["time_umap_first"]) * 100
        )

    # ----------------------------------------------------------
    # 5. HDBSCAN clustering on 3D UMAP positions (primary seed)
    # ----------------------------------------------------------
    log.info("=== 5. HDBSCAN clustering ===")
    hdb = HDBSCAN(
        min_cluster_size=HDBSCAN_MIN_CLUSTER_SIZE,
        min_samples=HDBSCAN_MIN_SAMPLES,
        cluster_selection_method="eom",
        allow_single_cluster=True,
    )
    with _Timer("hdbscan") as t:
        cluster_labels: np.ndarray = hdb.fit_predict(positions_3d)
    results["time_hdbscan"] = t.elapsed

    n_clusters = len(set(cluster_labels.tolist()) - {-1})
    noise_count = int((cluster_labels == -1).sum())
    noise_frac = noise_count / vocab_size
    results.update({
        "n_clusters": n_clusters,
        "noise_count": noise_count,
        "noise_fraction": noise_frac,
    })
    log.info("Clusters: %d   Noise: %d (%.1f%%)", n_clusters, noise_count, noise_frac * 100)

    # ----------------------------------------------------------
    # 6. Annotation metrics (NMI / AMI / ARI) — primary seed
    # ----------------------------------------------------------
    log.info("=== 6. Annotation metrics (primary seed) ===")
    annotation_data: dict = {}
    for ann_key in ANNOTATORS:
        log.info("  Annotating with: %s", ann_key)
        try:
            ann_result = _compute_annotation_metrics(cluster_labels, token_texts, ann_key)
            annotation_data[ann_key] = ann_result
            log.info(
                "  %s — labelled=%d (%.1f%%)  NMI=%.4f  AMI=%.4f  ARI=%.4f",
                ann_key,
                ann_result["labelled_count"],
                ann_result["pct_labelled"],
                ann_result["nmi"] or 0.0,
                ann_result["ami"] or 0.0,
                ann_result["ari"] or 0.0,
            )
        except Exception as exc:
            log.error("  %s failed: %s", ann_key, exc)
            annotation_data[ann_key] = {"error": str(exc)}

    # Store stripped version for JSON (no large lists)
    results["annotation"] = {
        k: {kk: vv for kk, vv in v.items() if kk not in ("valid_indices", "gt_labels")}
        for k, v in annotation_data.items()
    }

    # ----------------------------------------------------------
    # 6b. Permutation significance tests (primary seed labels)
    # ----------------------------------------------------------
    log.info("=== 6b. Permutation tests (%d permutations) ===", N_PERMUTATIONS)
    perm_results: dict = {}
    for ann_key in ANNOTATORS:
        ann = annotation_data.get(ann_key, {})
        if "error" in ann or ann.get("nmi") is None:
            continue
        valid_indices = ann["valid_indices"]
        gt_labels = ann["gt_labels"]
        valid_indices_arr = np.array(valid_indices, dtype=np.intp)
        pred_at_valid = cluster_labels[valid_indices_arr]
        non_noise = pred_at_valid != -1
        pred_sub = pred_at_valid[non_noise].tolist()
        true_sub = [gt_labels[i] for i, keep in enumerate(non_noise) if keep]
        log.info("  Running permutation test for %s (%d labels) ...", ann_key, len(pred_sub))
        perm_results[ann_key] = _permutation_test(true_sub, pred_sub, N_PERMUTATIONS, rng)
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
    # 7. Intra-cluster cosine similarity (high-dim, sampled)
    # ----------------------------------------------------------
    log.info("=== 7. Intra-cluster cosine similarity ===")
    cosine_stats = _intra_cluster_cosine(cluster_labels, embeddings, rng, COSINE_SAMPLE_PER_CLUSTER)
    results["intra_cluster_cosine"] = cosine_stats
    log.info(
        "  mean=%.4f  median=%.4f  min=%.4f  max=%.4f  (over %d clusters)",
        cosine_stats["mean"], cosine_stats["median"],
        cosine_stats["min"], cosine_stats["max"],
        cosine_stats["n_clusters_measured"],
    )

    # ----------------------------------------------------------
    # 7b. Cosine null baseline (random cluster reassignment)
    # ----------------------------------------------------------
    log.info("=== 7b. Cosine null baseline ===")
    cosine_null = _cosine_null_baseline(cluster_labels, embeddings, rng, COSINE_SAMPLE_PER_CLUSTER)
    results["intra_cluster_cosine_null"] = cosine_null
    log.info(
        "  null mean=%.4f  (vs observed %.4f — delta=%.4f)",
        cosine_null["mean"], cosine_stats["mean"],
        cosine_stats["mean"] - cosine_null["mean"],
    )

    # ----------------------------------------------------------
    # 7c. HDBSCAN parameter sensitivity sweep (reuses existing UMAP positions)
    # ----------------------------------------------------------
    log.info("=== 7c. HDBSCAN parameter sweep (%d configs) ===", len(HDBSCAN_SWEEP_CONFIGS))
    annotation_cache_for_sweep = {
        k: {"valid_indices": v["valid_indices"], "gt_labels": v["gt_labels"]}
        for k, v in annotation_data.items()
        if "valid_indices" in v
    }
    sweep_rows = _hdbscan_sweep(positions_3d, annotation_cache_for_sweep, vocab_size, HDBSCAN_SWEEP_CONFIGS)
    results["hdbscan_sweep"] = sweep_rows

    # ----------------------------------------------------------
    # 8. Cluster composition (top 8 clusters by WN annotation density)
    # ----------------------------------------------------------
    log.info("=== 8. Cluster composition ===")
    wn_data = annotation_data.get("wordnet", {})
    composition = _cluster_composition(
        cluster_labels, token_texts,
        wn_data.get("valid_indices", []),
        wn_data.get("gt_labels", []),
    )
    results["cluster_composition"] = composition
    for cid, info in list(composition.items())[:5]:
        log.info(
            "  C%s  %-22s  size=%d  examples: %s",
            cid, info["dominant_supersense"], info["total_members"],
            ", ".join(info["example_tokens"][:5]),
        )

    # ----------------------------------------------------------
    # 9. Trajectory generation × 3 prompts
    # ----------------------------------------------------------
    log.info("=== 9. Trajectory generation ===")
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

        analysis = _analyze_trajectory(steps, token_ids, cluster_labels, composition)
        trajectory_results[category] = {"prompt": prompt, **analysis}
        log.info(
            "  -> %d steps  unique_clusters=%d  avg_entropy=%.4f",
            len(steps),
            analysis["unique_clusters_visited"],
            analysis["avg_entropy"] or 0.0,
        )
        log.info("     tokens: %s", "".join(analysis["tokens_generated"][:30]))

    results["trajectories"] = trajectory_results

    # ----------------------------------------------------------
    # 10. Hardware context
    # ----------------------------------------------------------
    try:
        import torch
        results["hardware"] = {
            "device": "cuda" if torch.cuda.is_available() else "cpu",
            "cuda_device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        }
    except Exception:
        results["hardware"] = {"device": "unknown"}

    # ----------------------------------------------------------
    # Write outputs
    # ----------------------------------------------------------
    out_dir = Path(__file__).parent
    json_path = out_dir / "chapter5_results.json"
    txt_path  = out_dir / "chapter5_results.txt"

    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    log.info("Saved %s", json_path)

    _write_latex_txt(results, txt_path)
    log.info("Saved %s", txt_path)

    # Print to stdout for immediate copy-paste
    print("\n" + txt_path.read_text(encoding="utf-8"))


# ============================================================
# LaTeX-ready text output
# ============================================================

def _fmt(val, fmt=".3f", fallback="[PENDING]") -> str:
    if val is None:
        return fallback
    try:
        return format(val, fmt)
    except (TypeError, ValueError):
        return str(val)


def _write_latex_txt(r: dict, path: Path) -> None:
    wn  = r.get("annotation", {}).get("wordnet", {})
    wns = r.get("annotation", {}).get("wordnet_synset", {})
    cos = r.get("intra_cluster_cosine", {})
    cos_null = r.get("intra_cluster_cosine_null", {})
    traj = r.get("trajectories", {})
    comp = r.get("cluster_composition", {})
    perm = r.get("permutation_tests", {})

    lines: list[str] = [
        "=" * 70,
        "CHAPTER 5 PLACEHOLDER VALUES",
        "Generated by eval_chapter5.py — paste directly into ThesisWithTemplate.tex",
        "=" * 70,
        "",
        "--- Section 5.1.1: Experimental Setup ---",
        f"WordNet annotated tokens:       {wn.get('labelled_count', '?')} "
        f"= {_fmt(wn.get('pct_labelled'), '.1f')}% of vocabulary",
        f"WordNet Synset annotated tokens: {wns.get('labelled_count', '?')} "
        f"= {_fmt(wns.get('pct_labelled'), '.1f')}% of vocabulary",
        "",
        "--- Table 5.1: Clustering Quality Metrics (primary seed) ---",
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
        pt = perm.get(ann_key, {})
        pv   = pt.get("p_value",   {}) if pt else {}
        nm   = pt.get("null_mean", {}) if pt else {}
        ns   = pt.get("null_std",  {}) if pt else {}
        np95 = pt.get("null_p95",  {}) if pt else {}
        lines.append(
            f"  {label:<14}  "
            f"p(NMI)={_fmt(pv.get('nmi'), '.4f')}  "
            f"p(AMI)={_fmt(pv.get('ami'), '.4f')}  "
            f"p(ARI)={_fmt(pv.get('ari'), '.4f')}  "
            f"null_ARI={_fmt(nm.get('ari'), '.4f')}±{_fmt(ns.get('ari'), '.4f')}  "
            f"null_ARI_p95={_fmt(np95.get('ari'), '.4f')}"
        )

    sweep = r.get("hdbscan_sweep", [])
    lines += [
        "",
        "--- Table: HDBSCAN Parameter Sensitivity Sweep ---",
        f"  {'mcs':>4}  {'ms':>3}  {'clusters':>8}  {'noise%':>7}  "
        f"{'NMI_ss':>7}  {'AMI_ss':>7}  {'NMI_hyp':>8}  {'AMI_hyp':>8}",
    ]
    for row in sweep:
        wn_r  = row.get("wordnet", {})
        wns_r = row.get("wordnet_synset", {})
        primary = (
            row["min_cluster_size"] == HDBSCAN_MIN_CLUSTER_SIZE
            and row["min_samples"] == HDBSCAN_MIN_SAMPLES
        )
        marker = " <-- primary" if primary else ""
        lines.append(
            f"  {row['min_cluster_size']:>4}  {row['min_samples']:>3}  "
            f"{row['n_clusters']:>8}  {row['noise_fraction']*100:>6.1f}%  "
            f"{_fmt(wn_r.get('nmi'), '.3f'):>7}  {_fmt(wn_r.get('ami'), '.3f'):>7}  "
            f"{_fmt(wns_r.get('nmi'), '.3f'):>8}  {_fmt(wns_r.get('ami'), '.3f'):>8}"
            f"{marker}"
        )

    lines += [
        "",
        "--- Table 5.2: Intra-cluster Cosine Similarity (high-dim) ---",
        f"Observed mean intra-cluster cosine:   {_fmt(cos.get('mean'), '.4f')}",
        f"Observed median:                      {_fmt(cos.get('median'), '.4f')}",
        f"Observed min / max:                   {_fmt(cos.get('min'), '.4f')} / {_fmt(cos.get('max'), '.4f')}",
        f"Null baseline mean (random labels):   {_fmt(cos_null.get('mean'), '.4f')}",
        f"Delta (observed - null):              {_fmt((cos.get('mean') or 0) - (cos_null.get('mean') or 0), '.4f')}",
        f"(Computed over {cos.get('n_clusters_measured', '?')} clusters, "
        f"up to {COSINE_SAMPLE_PER_CLUSTER} tokens sampled per cluster)",
        "",
        "--- Section 5.1.4: Noise Point Analysis ---",
        f"Noise tokens: {r.get('noise_count', '?')} "
        f"({_fmt(r.get('noise_fraction', 0) * 100 if r.get('noise_fraction') is not None else None, '.1f')}% of vocabulary)",
        f"Total clusters found: {r.get('n_clusters', '?')}",
        f"Vocabulary size:      {r.get('vocab_size', '?')}",
        "",
        "--- Table 5.3: Cluster Composition Examples ---",
        f"{'Cluster ID':<12} {'Dominant Supersense':<28} {'Size':>6}  Example Tokens",
    ]
    for cid, info in comp.items():
        lines.append(
            f"C{cid:<11} {info['dominant_supersense']:<28} "
            f"{info['total_members']:>6}  "
            f"{', '.join(info['example_tokens'][:6])}"
        )

    lines += [
        "",
        "--- Table 5.4: Loading and Computation Times ---",
        f"Model loading (GPT-2 small):    {_fmt(r.get('time_model_load'), '.1f')} s",
        f"UMAP projection (first run):    {_fmt(r.get('time_umap_first'), '.1f')} s",
        f"UMAP projection (cached):       {_fmt(r.get('time_umap_cached'), '.1f')} s",
        f"HDBSCAN clustering:             {_fmt(r.get('time_hdbscan'), '.1f')} s",
        f"Generation (technical, 50 tok): {_fmt(r.get('time_gen_technical'), '.1f')} s",
        f"Generation (literary,  50 tok): {_fmt(r.get('time_gen_literary'), '.1f')} s",
        f"Generation (factual,   50 tok): {_fmt(r.get('time_gen_factual'), '.1f')} s",
        f"UMAP cache speedup:             {_fmt(r.get('umap_speedup_pct'), '.0f')}%",
        "",
        "--- Section 5.2: Trajectory Interpretability ---",
    ]
    for cat, tr in traj.items():
        tokens_str = "".join(tr.get("tokens_generated", [])[:25])
        ss_str = ", ".join(tr.get("supersenses_visited", [])[:8]) or "(none annotated)"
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
        "--- Hardware (for table caption) ---",
        f"  Device: {hw.get('device', 'unknown')}",
        f"  CUDA:   {hw.get('cuda_device_name', 'N/A')}",
        "",
        "=" * 70,
    ]

    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
