"""
Server-side cluster state for the vocabulary HDBSCAN step.

Clustering (HDBSCAN) and WordNet validation are separate operations:
  GET /vocabulary/cluster  — runs HDBSCAN, stores state here
  GET /vocabulary/validate — reads state here, runs WordNet scoring only

The model_hash ties cluster labels to the UMAP fit that produced them.
If the UMAP is refitted, the hash changes and validation returns HTTP 400
asking the user to re-cluster before re-validating.

State is persisted to disk so it survives across uvicorn workers and restarts.
"""
import hashlib
import logging
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import joblib
import numpy as np

from core.constants import CACHE_APP_NAME

logger = logging.getLogger(__name__)


def _get_default_cache_dir() -> Path:
    """Return platform-specific cache directory."""
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    elif os.name == "posix":
        base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    else:
        base = Path.home()
    return base / CACHE_APP_NAME


@dataclass
class VocabularyClusterState:
    labels: np.ndarray        # shape (vocab_size,), -1 = noise
    model_hash: str           # from VocabularyCache.model_hash — staleness key
    n_clusters: int
    noise_fraction: float
    min_cluster_size: int
    min_samples: int
    embedding_space: Optional[str]
    token_id_to_cluster: dict  # {token_id: cluster_id} — exact lookup, built at cluster time

    def to_dict(self) -> dict:
        """Serialize to dict for joblib."""
        return {
            "labels": self.labels,
            "model_hash": self.model_hash,
            "n_clusters": self.n_clusters,
            "noise_fraction": self.noise_fraction,
            "min_cluster_size": self.min_cluster_size,
            "min_samples": self.min_samples,
            "embedding_space": self.embedding_space,
            "token_id_to_cluster": self.token_id_to_cluster,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "VocabularyClusterState":
        """Deserialize from dict."""
        token_id_to_cluster = data.get("token_id_to_cluster")
        if not token_id_to_cluster:
            logger.warning(
                "Loaded cluster state is missing token_id_to_cluster — persisted file "
                "predates this version. Cluster badges will be unavailable until you "
                "re-run /vocabulary/cluster."
            )
            token_id_to_cluster = {}
        return cls(
            labels=data["labels"],
            model_hash=data["model_hash"],
            n_clusters=data["n_clusters"],
            noise_fraction=data["noise_fraction"],
            min_cluster_size=data["min_cluster_size"],
            min_samples=data["min_samples"],
            embedding_space=data.get("embedding_space"),
            token_id_to_cluster=token_id_to_cluster,
        )


_cache_dir: Path = _get_default_cache_dir()
_cluster_state: Optional[VocabularyClusterState] = None
_cluster_lock = threading.Lock()


def _get_state_path() -> Path:
    """Path for persisted cluster state."""
    try:
        _cache_dir.mkdir(parents=True, exist_ok=True)
    except (PermissionError, OSError) as e:
        logger.warning("Failed to create cache directory %s: %s", _cache_dir, e)
        import tempfile
        fallback = Path(tempfile.gettempdir()) / CACHE_APP_NAME
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback / "cluster_state.joblib"
    return _cache_dir / "cluster_state.joblib"


def _load_state_from_disk() -> Optional[VocabularyClusterState]:
    """Load cluster state from disk if available."""
    path = _get_state_path()
    if not path.exists():
        return None
    try:
        data = joblib.load(path)
        state = VocabularyClusterState.from_dict(data)
        logger.info("Loaded cluster state from disk: %d clusters", state.n_clusters)
        return state
    except Exception as e:
        logger.error("Failed to load cluster state from disk: %s", e)
        return None


def _save_state_to_disk(state: VocabularyClusterState) -> None:
    """Persist cluster state to disk."""
    path = _get_state_path()
    try:
        joblib.dump(state.to_dict(), path)
        logger.info("Saved cluster state to disk: %s", path)
    except Exception as e:
        logger.error("Failed to save cluster state to disk: %s", e)


def _clear_state_on_disk() -> None:
    """Remove persisted cluster state from disk."""
    path = _get_state_path()
    if path.exists():
        try:
            path.unlink()
            logger.info("Cleared cluster state from disk")
        except Exception as e:
            logger.error("Failed to clear cluster state from disk: %s", e)


def get_cluster_state() -> Optional[VocabularyClusterState]:
    """Get current cluster state.

    Returns in-memory state if available, otherwise attempts to load from disk.
    This ensures state persists across uvicorn worker processes.
    """
    global _cluster_state
    with _cluster_lock:
        if _cluster_state is not None:
            return _cluster_state
        # Try loading from disk (e.g., different worker process)
        _cluster_state = _load_state_from_disk()
        return _cluster_state


def set_cluster_state(state: VocabularyClusterState) -> None:
    """Set cluster state and persist to disk."""
    global _cluster_state
    with _cluster_lock:
        _cluster_state = state
    _save_state_to_disk(state)


def clear_cluster_state() -> None:
    """Clear cluster state from memory and disk."""
    global _cluster_state
    with _cluster_lock:
        _cluster_state = None
    _clear_state_on_disk()
