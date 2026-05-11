"""
Server-side cluster state for the vocabulary HDBSCAN step.

Clustering (HDBSCAN) and WordNet validation are separate operations:
  GET /vocabulary/cluster  — runs HDBSCAN, stores state here
  GET /vocabulary/validate — reads state here, runs WordNet scoring only

The model_hash ties cluster labels to the UMAP fit that produced them.
If the UMAP is refitted, the hash changes and validation returns HTTP 400
asking the user to re-cluster before re-validating.
"""
import threading
from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class VocabularyClusterState:
    labels: np.ndarray        # shape (vocab_size,), -1 = noise
    model_hash: str           # from VocabularyCache.model_hash — staleness key
    n_clusters: int
    noise_fraction: float
    min_cluster_size: int
    min_samples: int
    embedding_space: Optional[str]


_cluster_state: Optional[VocabularyClusterState] = None
_cluster_lock = threading.Lock()


def get_cluster_state() -> Optional[VocabularyClusterState]:
    with _cluster_lock:
        return _cluster_state


def set_cluster_state(state: VocabularyClusterState) -> None:
    global _cluster_state
    with _cluster_lock:
        _cluster_state = state


def clear_cluster_state() -> None:
    global _cluster_state
    with _cluster_lock:
        _cluster_state = None
