"""
Evaluate H2: Trajectory Separability by Topic

Quantitative operationalization for Hypothesis 2:
"Trajectories for topically distinct prompts will be visually separable,
and dominant clusters will be labelable with coherent semantic topics."

This script:
1. Loads a model and fits vocabulary UMAP + clustering
2. Generates trajectories for prompts across distinct topic categories
3. Computes cluster distributions per trajectory
4. Calculates Jensen-Shannon Divergence between topic-category averages
5. Reports inter-topic vs intra-topic separation metrics

Usage:
    cd backend && python scripts/evaluate_trajectory_separability.py

Requirements:
    - Backend server running on http://localhost:8000
    - model loaded via /api/load-model
    - vocabulary UMAP fitted via /api/vocabulary/positions
    - vocabulary clustered via /api/vocabulary/cluster
"""

import json
import sys
import time
from collections import Counter
from typing import Optional

import numpy as np
import requests

API_URL = "http://localhost:8000/api"

# ---------------------------------------------------------------------------
# Prompt set: at least 3 topically distinct categories, 3 prompts each
# ---------------------------------------------------------------------------

PROMPT_SET = {
    "technical": [
        "Explain how a hash table works and why it provides O(1) average lookup time.",
        "Describe the difference between TCP and UDP protocols in computer networking.",
        "What is the role of the transformer architecture in modern large language models?",
    ],
    "literary": [
        "Describe a sunset over the ocean using vivid metaphor and sensory detail.",
        "Write a short paragraph about the feeling of walking through an ancient forest.",
        "Capture the atmosphere of a rainy city street at midnight in prose.",
    ],
    "factual": [
        "What were the primary causes of the French Revolution in 1789?",
        "Summarize the key events of the Apollo 11 moon landing mission.",
        "Explain the process of photosynthesis and its importance to life on Earth.",
    ],
}

GENERATION_PARAMS = {
    "max_tokens": 50,
    "temperature": 0.7,
    "top_k": 10,
    "top_p": 0.9,
}


# ---------------------------------------------------------------------------
# Jensen-Shannon Divergence
# ---------------------------------------------------------------------------

def _kl_divergence(p: np.ndarray, q: np.ndarray, eps: float = 1e-10) -> float:
    """KL divergence D(p || q) with smoothing to avoid log(0)."""
    p = np.clip(p, eps, 1.0)
    q = np.clip(q, eps, 1.0)
    return float(np.sum(p * np.log(p / q)))


def jensen_shannon_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """JSD(p, q) = 0.5 * KL(p || m) + 0.5 * KL(q || m) where m = 0.5(p+q).

    Bounds: [0, 1] when using base-2 log.  We use natural log here so the
    upper bound is ln(2);  for interpretability we normalise by ln(2).
    """
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    m = 0.5 * (p + q)
    jsd = 0.5 * _kl_divergence(p, m) + 0.5 * _kl_divergence(q, m)
    # Normalise by ln(2) to put in [0, 1]
    return jsd / np.log(2)


# ---------------------------------------------------------------------------
# API helpers
# ---------------------------------------------------------------------------

def _api_ok(res: requests.Response, action: str) -> bool:
    if res.status_code != 200:
        print(f"[ERROR] {action}: HTTP {res.status_code} – {res.text[:200]}")
        return False
    return True


def load_model(provider_name: str = "huggingface", model_path: str = "gpt2") -> bool:
    print(f"Loading model {provider_name}/{model_path} ...")
    res = requests.post(
        f"{API_URL}/load-model",
        params={"provider_name": provider_name, "model_path": model_path},
    )
    if not _api_ok(res, "load-model"):
        return False
    print("  Model loaded.")
    return True


def ensure_vocabulary_fitted(provider_name: str, model_path: str) -> bool:
    print("Ensuring vocabulary UMAP is fitted ...")
    res = requests.get(
        f"{API_URL}/vocabulary/positions",
        params={"provider_name": provider_name, "model_name": model_path},
    )
    if not _api_ok(res, "vocabulary/positions"):
        return False
    data = res.json()
    print(f"  Vocab size: {data['vocab_size']}, cached: {data['is_cached']}")
    return True


def cluster_vocabulary(min_cluster_size: int = 30, min_samples: int = 5) -> Optional[dict]:
    print(f"Clustering vocabulary (min_cluster_size={min_cluster_size}, min_samples={min_samples}) ...")
    res = requests.get(
        f"{API_URL}/vocabulary/cluster",
        params={"min_cluster_size": min_cluster_size, "min_samples": min_samples},
    )
    if not _api_ok(res, "vocabulary/cluster"):
        return None
    data = res.json()
    print(f"  Clusters: {data['n_clusters']}, noise_fraction: {data['noise_fraction']:.3f}")
    return data


def generate_trajectory(prompt: str, provider: str = "huggingface") -> list[dict]:
    """Call /api/generate and parse SSE stream into a list of TrajectoryStep dicts."""
    payload = {
        "prompt": prompt,
        "model_provider": provider,
        **GENERATION_PARAMS,
    }
    res = requests.post(
        f"{API_URL}/generate",
        json=payload,
        stream=True,
        headers={"Accept": "text/event-stream"},
    )
    if res.status_code != 200:
        print(f"[ERROR] generate: HTTP {res.status_code}")
        return []

    steps: list[dict] = []
    for line in res.iter_lines(decode_unicode=True):
        if not line or not line.startswith("data: "):
            continue
        data_str = line[len("data: "):]
        if data_str.strip() == "":
            continue
        try:
            event = json.loads(data_str)
        except json.JSONDecodeError:
            continue

        # Ignore completion / error events
        if "status" in event or "error" in event:
            continue

        # Must look like a TrajectoryStep (has 'step' and 'token')
        if "step" in event and "token" in event:
            steps.append(event)

    return steps


# ---------------------------------------------------------------------------
# Analysis helpers
# ---------------------------------------------------------------------------

def trajectory_cluster_histogram(steps: list[dict], all_cluster_ids: list[int]) -> np.ndarray:
    """Return a normalised histogram over cluster IDs for this trajectory.

    Noise (-1) and missing cluster_id are ignored so that the histogram
    reflects only semantically-clustered tokens.
    """
    valid_clusters = [
        s["cluster_id"] for s in steps
        if s.get("cluster_id") is not None and s["cluster_id"] != -1
    ]
    if not valid_clusters:
        # Return uniform distribution over all clusters as a fallback
        n = len(set(c for c in all_cluster_ids if c != -1))
        if n == 0:
            return np.array([1.0])
        return np.full(n, 1.0 / n)

    # Map each unique non-noise cluster ID to a dense index
    unique_clusters = sorted({c for c in all_cluster_ids if c != -1})
    idx_map = {cid: i for i, cid in enumerate(unique_clusters)}

    counts = np.zeros(len(unique_clusters), dtype=np.float64)
    for cid in valid_clusters:
        if cid in idx_map:
            counts[idx_map[cid]] += 1

    # Normalise
    total = counts.sum()
    if total == 0:
        return np.full(len(unique_clusters), 1.0 / len(unique_clusters))
    return counts / total


def average_histogram(histograms: list[np.ndarray]) -> np.ndarray:
    """Element-wise mean of a list of equal-length histograms."""
    if not histograms:
        raise ValueError("Empty histogram list")
    return np.mean(np.stack(histograms, axis=0), axis=0)


def pairwise_jsd_matrix(histograms: list[np.ndarray]) -> np.ndarray:
    """Return an N×N matrix of JSD values."""
    n = len(histograms)
    mat = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            mat[i, j] = mat[j, i] = jensen_shannon_divergence(histograms[i], histograms[j])
    return mat


# ---------------------------------------------------------------------------
# Main evaluation flow
# ---------------------------------------------------------------------------

def save_results(
    output_path: str,
    cluster_data: dict,
    avg_histograms: dict[str, np.ndarray],
    category_histograms: dict[str, list[np.ndarray]],
    inter_jsd_values: list[float],
    intra_jsd_values: list[float],
    trajectories: dict[str, list[list[dict]]],
) -> None:
    """Serialize evaluation results to JSON."""
    # Build cluster info lookup from cluster_data
    cluster_lookup = {c["id"]: c for c in cluster_data.get("clusters", [])}

    # Build per-category summary with top clusters and their tokens
    category_summaries = {}
    for category, avg in avg_histograms.items():
        top_indices = np.argsort(avg)[-5:][::-1]
        top_clusters = []
        for idx in top_indices:
            if avg[idx] < 0.01:
                continue
            cid = int(idx)
            info = cluster_lookup.get(cid, {})
            top_clusters.append({
                "cluster_id": cid,
                "fraction": float(avg[idx]),
                "top_tokens": info.get("top_tokens", [])[:10],
            })
        category_summaries[category] = {
            "top_clusters": top_clusters,
            "trajectory_count": len(trajectories.get(category, [])),
            "avg_step_count": np.mean([len(t) for t in trajectories.get(category, [])]) if trajectories.get(category) else 0,
        }

    # Compute per-category intra-JSD stats
    intra_stats = {}
    for category, hists in category_histograms.items():
        if len(hists) < 2:
            intra_stats[category] = {"mean": None, "min": None, "max": None}
            continue
        mat = pairwise_jsd_matrix(hists)
        vals = mat[np.triu_indices_from(mat, k=1)]
        intra_stats[category] = {
            "mean": float(vals.mean()),
            "min": float(vals.min()),
            "max": float(vals.max()),
        }

    # Inter-topic pairwise JSD
    categories = list(avg_histograms.keys())
    inter_pairs = []
    idx = 0
    for i in range(len(categories)):
        for j in range(i + 1, len(categories)):
            inter_pairs.append({
                "category_a": categories[i],
                "category_b": categories[j],
                "jsd": float(inter_jsd_values[idx]),
            })
            idx += 1

    results = {
        "model": "gpt2",
        "provider": "huggingface",
        "vocab_size": cluster_data.get("total_tokens"),
        "n_clusters": cluster_data.get("n_clusters"),
        "noise_fraction": cluster_data.get("noise_fraction"),
        "min_cluster_size": cluster_data.get("min_cluster_size"),
        "min_samples": cluster_data.get("min_samples"),
        "metrics": {
            "mean_inter_topic_jsd": float(np.mean(inter_jsd_values)) if inter_jsd_values else None,
            "mean_intra_topic_jsd": float(np.mean(intra_jsd_values)) if intra_jsd_values else None,
            "inter_intra_ratio": float(np.mean(inter_jsd_values) / np.mean(intra_jsd_values)) if inter_jsd_values and intra_jsd_values and np.mean(intra_jsd_values) > 0 else None,
        },
        "inter_topic_pairs": inter_pairs,
        "intra_topic_stats": intra_stats,
        "category_summaries": category_summaries,
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved to: {output_path}")


def qualitative_analysis(cluster_data: dict, avg_histograms: dict[str, np.ndarray]) -> None:
    """Print qualitative description of dominant clusters per topic."""
    cluster_lookup = {c["id"]: c for c in cluster_data.get("clusters", [])}

    print("\nQualitative cluster analysis:")
    print("-" * 70)
    for category, avg in avg_histograms.items():
        top_indices = np.argsort(avg)[-3:][::-1]
        print(f"\n[{category}]")
        for idx in top_indices:
            if avg[idx] < 0.01:
                continue
            cid = int(idx)
            info = cluster_lookup.get(cid, {})
            tokens = info.get("top_tokens", [])[:8]
            print(f"  Cluster {cid} ({avg[idx]:.1%}): {', '.join(tokens)}")


def main() -> int:
    print("=" * 70)
    print("H2 Trajectory Separability Evaluation")
    print("=" * 70)

    provider = "huggingface"
    model_path = "gpt2"

    # 1. Load model ------------------------------------------------------------
    if not load_model(provider, model_path):
        return 1

    # 2. Fit vocabulary UMAP ---------------------------------------------------
    if not ensure_vocabulary_fitted(provider, model_path):
        return 1

    # 3. Cluster vocabulary ----------------------------------------------------
    cluster_data = cluster_vocabulary(min_cluster_size=30, min_samples=5)
    if cluster_data is None:
        return 1

    token_cluster_ids = cluster_data["token_cluster_ids"]
    n_clusters = cluster_data["n_clusters"]
    print(f"  Total tokens: {len(token_cluster_ids)}, clusters: {n_clusters}")

    # 4. Generate trajectories for all prompts ---------------------------------
    print("\nGenerating trajectories ...")
    trajectories: dict[str, list[list[dict]]] = {cat: [] for cat in PROMPT_SET}

    for category, prompts in PROMPT_SET.items():
        for prompt in prompts:
            print(f"  [{category}] {prompt[:60]}...")
            steps = generate_trajectory(prompt, provider)
            if not steps:
                print(f"    [WARN] No steps returned")
                continue
            print(f"    -> {len(steps)} steps")
            trajectories[category].append(steps)
            # Small polite delay between generations
            time.sleep(0.5)

    # 5. Compute cluster histograms --------------------------------------------
    print("\nComputing cluster histograms ...")
    category_histograms: dict[str, list[np.ndarray]] = {cat: [] for cat in PROMPT_SET}

    for category, traj_list in trajectories.items():
        for steps in traj_list:
            hist = trajectory_cluster_histogram(steps, token_cluster_ids)
            category_histograms[category].append(hist)

    # 6. Average histogram per category ----------------------------------------
    print("\nAverage distributions per topic:")
    avg_histograms: dict[str, np.ndarray] = {}
    for category, hists in category_histograms.items():
        if not hists:
            print(f"  [{category}] NO DATA")
            continue
        avg = average_histogram(hists)
        avg_histograms[category] = avg
        # Report top-3 dominant clusters
        top3 = np.argsort(avg)[-3:][::-1]
        top3_str = ", ".join(f"C{i}:{avg[i]:.3f}" for i in top3)
        print(f"  [{category}] top clusters: {top3_str}")

    # 7. Inter-topic JSD -------------------------------------------------------
    print("\nInter-topic Jensen-Shannon Divergence:")
    categories = list(avg_histograms.keys())
    inter_jsd_values: list[float] = []
    for i in range(len(categories)):
        for j in range(i + 1, len(categories)):
            cat_i, cat_j = categories[i], categories[j]
            jsd_val = jensen_shannon_divergence(avg_histograms[cat_i], avg_histograms[cat_j])
            inter_jsd_values.append(jsd_val)
            print(f"  JSD({cat_i}, {cat_j}) = {jsd_val:.4f}")

    if inter_jsd_values:
        print(f"  Mean inter-topic JSD = {np.mean(inter_jsd_values):.4f}")

    # 8. Intra-topic JSD -------------------------------------------------------
    print("\nIntra-topic Jensen-Shannon Divergence (within-category variance):")
    intra_jsd_values: list[float] = []
    for category, hists in category_histograms.items():
        if len(hists) < 2:
            print(f"  [{category}] N/A (only {len(hists)} trajectory)")
            continue
        mat = pairwise_jsd_matrix(hists)
        # Extract upper-triangle (excluding diagonal)
        vals = mat[np.triu_indices_from(mat, k=1)]
        intra_jsd_values.extend(vals.tolist())
        print(f"  [{category}] mean={vals.mean():.4f}, min={vals.min():.4f}, max={vals.max():.4f}")

    if intra_jsd_values:
        print(f"  Mean intra-topic JSD = {np.mean(intra_jsd_values):.4f}")

    # 9. Qualitative analysis --------------------------------------------------
    qualitative_analysis(cluster_data, avg_histograms)

    # 10. Save results ---------------------------------------------------------
    import datetime
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = f"scripts/evaluate_trajectory_separability_results_{timestamp}.json"
    save_results(
        output_path=output_path,
        cluster_data=cluster_data,
        avg_histograms=avg_histograms,
        category_histograms=category_histograms,
        inter_jsd_values=inter_jsd_values,
        intra_jsd_values=intra_jsd_values,
        trajectories=trajectories,
    )

    # 11. Summary --------------------------------------------------------------
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    if inter_jsd_values and intra_jsd_values:
        mean_inter = float(np.mean(inter_jsd_values))
        mean_intra = float(np.mean(intra_jsd_values))
        ratio = mean_inter / mean_intra if mean_intra > 0 else float("inf")
        print(f"Mean inter-topic JSD:   {mean_inter:.4f}")
        print(f"Mean intra-topic JSD:   {mean_intra:.4f}")
        print(f"Inter / Intra ratio:    {ratio:.2f}")
        if mean_inter > 0.3 and ratio > 1.5:
            print("\n=> H2 SUPPORTED: Trajectories are meaningfully separable by topic.")
        elif mean_inter > 0.2:
            print("\n=> H2 PARTIALLY SUPPORTED: Moderate separability; consider tuning HDBSCAN.")
        else:
            print("\n=> H2 NOT SUPPORTED: Trajectories are not clearly separable by topic.")
    else:
        print("Insufficient data to compute JSD metrics.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
