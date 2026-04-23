"""Compare two UMAP seeds numerically on vocabulary embeddings.

Run inside backend container, for example:
    python scripts/evaluate_seed_difference.py --provider huggingface --seed-a 42 --seed-b 55 --sample-size 2000
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path
from typing import List

import numpy as np
from sklearn.metrics import adjusted_rand_score

# Ensure backend root is importable when script is run as `python scripts/...`
BACKEND_ROOT = Path(__file__).resolve().parent.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from services.clustering import cluster_embeddings
from services.providers.registry import get_provider
from services.vocabulary_umap import VocabularyUMAPService


def _fingerprint(points: np.ndarray, decimals: int = 6) -> str:
    rounded = np.round(points.astype(np.float64), decimals=decimals)
    return hashlib.md5(rounded.tobytes()).hexdigest()


def _cluster_stats(points: np.ndarray, min_cluster_size: int, min_samples: int) -> tuple[np.ndarray, int, int]:
    labels, _ = cluster_embeddings(
        points.tolist(),
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
    )
    num_clusters = len(set(labels.tolist())) - (1 if -1 in labels else 0)
    num_noise = int(np.sum(labels == -1))
    return labels, num_clusters, num_noise


def _knn_overlap(points_a: np.ndarray, points_b: np.ndarray, k: int = 20, sample_n: int = 800) -> float:
    n = min(len(points_a), sample_n)
    if n < 3:
        return 1.0

    pa = points_a[:n]
    pb = points_b[:n]

    da = np.linalg.norm(pa[:, None, :] - pa[None, :, :], axis=2)
    db = np.linalg.norm(pb[:, None, :] - pb[None, :, :], axis=2)

    np.fill_diagonal(da, np.inf)
    np.fill_diagonal(db, np.inf)

    k_eff = min(k, n - 1)
    nna = np.argpartition(da, kth=k_eff - 1, axis=1)[:, :k_eff]
    nnb = np.argpartition(db, kth=k_eff - 1, axis=1)[:, :k_eff]

    overlaps: List[float] = []
    for i in range(n):
        sa = set(nna[i].tolist())
        sb = set(nnb[i].tolist())
        overlaps.append(len(sa & sb) / float(k_eff))

    return float(np.mean(overlaps))


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare two UMAP seeds numerically")
    parser.add_argument("--provider", default="huggingface", help="Model provider (default: huggingface)")
    parser.add_argument("--model", required=True, help="Model path/name (e.g. 'gpt2' for huggingface, 'sentence-transformers/all-MiniLM-L6-v2' for sentence-transformers)")
    parser.add_argument("--seed-a", type=int, default=42)
    parser.add_argument("--seed-b", type=int, default=55)
    parser.add_argument("--sample-size", type=int, default=2000)
    parser.add_argument("--n-neighbors", type=int, default=15)
    parser.add_argument("--min-dist", type=float, default=0.1)
    parser.add_argument("--min-cluster-size", type=int, default=30)
    parser.add_argument("--min-samples", type=int, default=10)
    args = parser.parse_args()

    provider = get_provider(args.provider)
    model_name = args.model
    provider.load_model(model_name)

    vocab = provider.get_tokenizer().get_vocab()  # token -> id
    token_by_id = sorted(vocab.items(), key=lambda kv: kv[1])

    sample_size = min(args.sample_size, len(token_by_id))
    selected = token_by_id[:sample_size]

    vocab_embeddings = provider.get_vocab_embeddings()
    selected_embeddings = {token: vocab_embeddings[token] for token, _ in selected}

    svc_a = VocabularyUMAPService(
        n_components=3,
        n_neighbors=args.n_neighbors,
        min_dist=args.min_dist,
        random_state=args.seed_a,
    )
    cloud_a = svc_a.fit(selected_embeddings, f"seed-{args.seed_a}-sample-{sample_size}")
    pts_a = cloud_a.positions_3d

    svc_b = VocabularyUMAPService(
        n_components=3,
        n_neighbors=args.n_neighbors,
        min_dist=args.min_dist,
        random_state=args.seed_b,
    )
    cloud_b = svc_b.fit(selected_embeddings, f"seed-{args.seed_b}-sample-{sample_size}")
    pts_b = cloud_b.positions_3d

    disp = np.linalg.norm(pts_a - pts_b, axis=1)

    labels_a, clusters_a, noise_a = _cluster_stats(pts_a, args.min_cluster_size, args.min_samples)
    labels_b, clusters_b, noise_b = _cluster_stats(pts_b, args.min_cluster_size, args.min_samples)

    ari = adjusted_rand_score(labels_a, labels_b)
    knn = _knn_overlap(pts_a, pts_b)

    hash_a = _fingerprint(pts_a)
    hash_b = _fingerprint(pts_b)

    print("=== Seed Comparison Report ===")
    print(f"Provider/model: {args.provider}/{model_name}")
    print(f"Sample size: {sample_size}")
    print(f"Seed A: {args.seed_a}")
    print(f"Seed B: {args.seed_b}")
    print()

    print("Coordinate fingerprints")
    print(f"- Seed {args.seed_a}: {hash_a}")
    print(f"- Seed {args.seed_b}: {hash_b}")
    print(f"- Fingerprints equal: {hash_a == hash_b}")
    print()

    print("Point displacement (same token index between clouds)")
    print(f"- Mean:   {disp.mean():.6f}")
    print(f"- Median: {np.median(disp):.6f}")
    print(f"- P95:    {np.percentile(disp, 95):.6f}")
    print(f"- Max:    {disp.max():.6f}")
    print()

    print("Neighborhood stability")
    print(f"- Mean k-NN overlap@20: {knn:.4f} (1.0 = identical local neighbors)")
    print()

    print("Cluster stability (HDBSCAN over reduced points)")
    print(f"- Seed {args.seed_a}: clusters={clusters_a}, noise={noise_a}")
    print(f"- Seed {args.seed_b}: clusters={clusters_b}, noise={noise_b}")
    print(f"- ARI: {ari:.4f} (1.0 = identical cluster assignments)")


if __name__ == "__main__":
    main()
