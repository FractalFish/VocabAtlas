#!/usr/bin/env python3
# pyright: reportMissingImports=false

"""Diagnose vocabulary hidden states vs input embeddings for HuggingFaceProvider.

Run inside backend container:
    python scripts/diagnose_hidden_states.py

This script:
1) Loads GPT-2 via HuggingFaceProvider
2) Computes vocabulary hidden states (last_hidden_states for single-token inputs)
3) Computes vocabulary input embeddings (token embedding table)
4) Samples ~1000 tokens systematically across the vocab
5) Reports variance / norm / cosine similarity stats
6) Runs UMAP(3D) + HDBSCAN on both spaces and reports cluster stats
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Tuple, cast

import numpy as np


# Ensure backend root is importable when run as `python scripts/...`
BACKEND_ROOT = Path(__file__).resolve().parent.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))


from services.providers.registry import get_provider


def _fmt_float(x: float) -> str:
    if math.isnan(x):
        return "nan"
    if abs(x) >= 1000 or (abs(x) > 0 and abs(x) < 1e-3):
        return f"{x:.6e}"
    return f"{x:.6f}"


def _describe_1d(x: np.ndarray) -> dict:
    x = np.asarray(x, dtype=np.float64)
    return {
        "mean": float(np.mean(x)),
        "std": float(np.std(x)),
        "min": float(np.min(x)),
        "p05": float(np.percentile(x, 5)),
        "p50": float(np.percentile(x, 50)),
        "p95": float(np.percentile(x, 95)),
        "max": float(np.max(x)),
    }


def _print_stats_block(title: str, stats: dict) -> None:
    print(title)
    for k in ["mean", "std", "min", "p05", "p50", "p95", "max"]:
        print(f"- {k:>4}: {_fmt_float(stats[k])}")


def _systematic_sample_ids(vocab_size: int, target_n: int = 1000) -> np.ndarray:
    target_n = max(1, int(target_n))
    step = max(1, vocab_size // target_n)
    ids = np.arange(0, vocab_size, step, dtype=np.int64)
    if len(ids) > target_n:
        ids = ids[:target_n]
    # Ensure last id is included when possible, to better cover tail.
    if vocab_size > 1 and (ids[-1] != vocab_size - 1):
        ids[-1] = vocab_size - 1
    return ids


def _index_by_token_id(token_ids: Iterable[int]) -> dict[int, int]:
    mapping: dict[int, int] = {}
    for i, tid in enumerate(token_ids):
        # Token IDs are unique in vocab; if duplicates occur, keep first occurrence.
        mapping.setdefault(int(tid), int(i))
    return mapping


def _select_rows_by_ids(embeddings: np.ndarray, token_ids: list[int], selected_ids: np.ndarray) -> np.ndarray:
    id_to_row = _index_by_token_id(token_ids)
    rows = []
    missing = 0
    for tid in selected_ids.tolist():
        idx = id_to_row.get(int(tid))
        if idx is None:
            missing += 1
            continue
        rows.append(embeddings[idx])
    if missing:
        raise RuntimeError(f"Missing {missing} selected token IDs in embedding table")
    return np.asarray(rows, dtype=np.float32)


def _l2_norms(x: np.ndarray) -> np.ndarray:
    return np.linalg.norm(x.astype(np.float64), axis=1)


def _dim_std(x: np.ndarray) -> np.ndarray:
    return np.std(x.astype(np.float64), axis=0)


def _pairwise_cosine_stats(x: np.ndarray) -> dict:
    x64 = x.astype(np.float64)
    norms = np.linalg.norm(x64, axis=1, keepdims=True)
    norms = np.clip(norms, 1e-12, None)
    xn = x64 / norms
    cos = xn @ xn.T  # (n,n)
    n = cos.shape[0]
    # Exclude diagonal
    mask = ~np.eye(n, dtype=bool)
    vals = cos[mask]
    return _describe_1d(vals)


@dataclass
class ClusterReport:
    n_points: int
    n_clusters: int
    n_noise: int
    noise_fraction: float
    largest_cluster: int


def _umap_hdbscan_report(x: np.ndarray, *, random_state: int = 42) -> Tuple[np.ndarray, ClusterReport]:
    import umap  # type: ignore
    from sklearn.cluster import HDBSCAN

    reducer = umap.UMAP(
        n_components=3,
        n_neighbors=15,
        min_dist=0.1,
        metric="euclidean",
        random_state=random_state,
    )
    pts = reducer.fit_transform(x)

    clusterer = HDBSCAN(
        min_cluster_size=10,
        min_samples=5,
        metric="euclidean",
        store_centers="centroid",
    )
    labels = clusterer.fit_predict(pts)

    n_noise = int(np.sum(labels == -1))
    unique = set(labels.tolist())
    n_clusters = len(unique) - (1 if -1 in unique else 0)
    largest = 0
    for lab in unique:
        if lab == -1:
            continue
        largest = max(largest, int(np.sum(labels == lab)))

    rep = ClusterReport(
        n_points=int(len(labels)),
        n_clusters=int(n_clusters),
        n_noise=int(n_noise),
        noise_fraction=float(n_noise / max(1, len(labels))),
        largest_cluster=int(largest),
    )
    return pts, rep


def _print_cluster_report(title: str, rep: ClusterReport) -> None:
    print(title)
    print(f"- points: {rep.n_points}")
    print(f"- clusters: {rep.n_clusters}")
    print(f"- noise points: {rep.n_noise} ({rep.noise_fraction:.3f})")
    print(f"- largest cluster size: {rep.largest_cluster}")


def _unique_rows_count(x: np.ndarray, decimals: int = 4) -> Tuple[int, int]:
    rounded = np.round(x.astype(np.float64), decimals=decimals)
    view = np.ascontiguousarray(rounded).view(np.dtype((np.void, rounded.dtype.itemsize * rounded.shape[1])))
    uniq = np.unique(view)
    return int(len(uniq)), int(len(rounded))


def main() -> None:
    print("=== Hidden States Diagnostic (HuggingFaceProvider / GPT-2) ===")

    provider = get_provider("huggingface")
    provider.load_model("gpt2")
    # Registry returns the abstract ModelProvider type; for diagnostics we need
    # HuggingFaceProvider-specific methods.
    hf: Any = provider

    tokenizer = cast(Any, hf.get_tokenizer())
    vocab_size = len(tokenizer)
    print(f"Model: gpt2")
    print(f"Vocab size: {vocab_size}")
    print(f"Device: {getattr(hf, 'device', 'unknown')}")
    print()

    # Compute full vocab tables (hidden states may be slower; use large batch_size for GPT-2).
    print("Computing vocab hidden states via provider.get_vocab_hidden_states() ...")
    hs_token_texts, hs_token_ids, hs_all = hf.get_vocab_hidden_states(batch_size=2048)
    print(f"- hidden states shape: {tuple(hs_all.shape)}")

    print("Computing vocab input embeddings via provider.get_vocab_embeddings_numpy() ...")
    emb_token_texts, emb_token_ids, emb_all = hf.get_vocab_embeddings_numpy()
    print(f"- input embeddings shape: {tuple(emb_all.shape)}")
    print()

    sample_ids = _systematic_sample_ids(vocab_size, target_n=1000)
    print(f"Sampling tokens: n={len(sample_ids)} (systematic), step≈{max(1, vocab_size // max(1, len(sample_ids)))}")
    print(f"First/last sampled token IDs: {int(sample_ids[0])} .. {int(sample_ids[-1])}")
    print()

    hs = _select_rows_by_ids(hs_all, hs_token_ids, sample_ids)
    emb = _select_rows_by_ids(emb_all, emb_token_ids, sample_ids)

    # Basic collapse checks
    hs_uniq, hs_n = _unique_rows_count(hs, decimals=4)
    emb_uniq, emb_n = _unique_rows_count(emb, decimals=4)
    print("Approx unique rows (rounded to 4 decimals)")
    print(f"- hidden states: {hs_uniq}/{hs_n}")
    print(f"- input embeddings: {emb_uniq}/{emb_n}")
    print()

    # Per-dimension std
    hs_dim = _dim_std(hs)
    emb_dim = _dim_std(emb)
    _print_stats_block("Per-dimension std (hidden states)", _describe_1d(hs_dim))
    _print_stats_block("Per-dimension std (input embeddings)", _describe_1d(emb_dim))
    print()

    # L2 norms
    hs_norm = _l2_norms(hs)
    emb_norm = _l2_norms(emb)
    _print_stats_block("L2 norm distribution (hidden states)", _describe_1d(hs_norm))
    _print_stats_block("L2 norm distribution (input embeddings)", _describe_1d(emb_norm))
    print()

    # Pairwise cosine similarity
    print("Pairwise cosine similarity stats (excluding diagonal) ...")
    hs_cos = _pairwise_cosine_stats(hs)
    emb_cos = _pairwise_cosine_stats(emb)
    _print_stats_block("Cosine similarity (hidden states)", hs_cos)
    _print_stats_block("Cosine similarity (input embeddings)", emb_cos)
    print()

    # UMAP + HDBSCAN
    print("UMAP(3D) + HDBSCAN clustering (quick) ...")
    _, hs_rep = _umap_hdbscan_report(hs, random_state=42)
    _, emb_rep = _umap_hdbscan_report(emb, random_state=42)
    _print_cluster_report("Cluster report (hidden states -> UMAP3D -> HDBSCAN)", hs_rep)
    _print_cluster_report("Cluster report (input embeddings -> UMAP3D -> HDBSCAN)", emb_rep)
    print()

    # Minimal qualitative signal: show a few sampled tokens to verify mapping is sane.
    vocab = tokenizer.get_vocab()  # token -> id
    # Invert vocab for display. (GPT-2 has unique IDs.)
    id_to_tok = {int(tid): tok for tok, tid in vocab.items()}
    show = [int(sample_ids[i]) for i in [0, len(sample_ids) // 2, -1] if len(sample_ids) > 0]
    print("Sanity check sampled tokens")
    for tid in show:
        tok = id_to_tok.get(tid, "<missing>")
        print(f"- id={tid}: token={repr(tok)}")


if __name__ == "__main__":
    main()
