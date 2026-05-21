import logging
import os
import re
import sys
from pathlib import Path
from typing import Optional, Tuple, Callable

import joblib
import numpy as np
import umap
from sklearn.preprocessing import StandardScaler

from core.constants import (
    CACHE_APP_NAME,
    DEFAULT_DIM_REDUCTION_RANDOM_STATE,
    DEFAULT_UMAP_METRIC,
    DEFAULT_UMAP_MIN_DIST,
    DEFAULT_UMAP_N_COMPONENTS,
    DEFAULT_UMAP_N_NEIGHBORS,
)
from .base import ProjectionProvider

logger = logging.getLogger(__name__)


def _get_default_cache_dir() -> Path:
    """Get cross-platform cache directory."""
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    cache_dir = base / CACHE_APP_NAME
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir


class UMAPProjection(ProjectionProvider):
    """UMAP-based projection provider."""

    PROJECTION_LABEL = "UMAP"

    PARAMETER_SCHEMA = [
        {
            "key": "n_components",
            "label": "Components",
            "type": "int",
            "min": 2,
            "max": 3,
            "step": 1,
            "default": 3,
            "hint": "Output dimensions (2 or 3 for visualization)",
        },
        {
            "key": "n_neighbors",
            "label": "Neighbors",
            "type": "int",
            "min": 2,
            "max": 200,
            "step": 1,
            "default": 15,
            "hint": "Local vs global structure trade-off",
        },
        {
            "key": "min_dist",
            "label": "Min Distance",
            "type": "float",
            "min": 0.0,
            "max": 1.0,
            "step": 0.01,
            "default": 0.1,
            "hint": "Cluster compactness",
        },
        {
            "key": "metric",
            "label": "Metric",
            "type": "choice",
            "options": ["cosine", "euclidean", "manhattan"],
            "default": "cosine",
            "hint": "Distance metric for embedding space",
        },
        {
            "key": "random_state",
            "label": "Random Seed",
            "type": "int",
            "min": 0,
            "max": 2147483647,
            "step": 1,
            "default": 123,
            "hint": "Reproducibility seed",
        },
    ]

    def __init__(
        self,
        n_components: int = DEFAULT_UMAP_N_COMPONENTS,
        n_neighbors: int = DEFAULT_UMAP_N_NEIGHBORS,
        min_dist: float = DEFAULT_UMAP_MIN_DIST,
        metric: str = DEFAULT_UMAP_METRIC,
        random_state: int = DEFAULT_DIM_REDUCTION_RANDOM_STATE,
        cache_dir: Optional[Path] = None,
    ) -> None:
        self.n_components = n_components
        self.n_neighbors = n_neighbors
        self.min_dist = min_dist
        self.metric = metric
        self.random_state = random_state
        self.cache_dir = cache_dir or _get_default_cache_dir()

        self._reducer: Optional[umap.UMAP] = None
        self._scaler: Optional[StandardScaler] = None
        self._positions: Optional[np.ndarray] = None
        self._token_ids: Optional[np.ndarray] = None
        self._cache_key: Optional[str] = None

    def _get_cache_paths(self, cache_key: str) -> Tuple[Path, Path, Path]:
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        except (PermissionError, OSError) as exc:
            logger.warning("Failed to create cache directory %s: %s", self.cache_dir, exc)
            import tempfile

            self.cache_dir = Path(tempfile.gettempdir()) / CACHE_APP_NAME
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        safe_key = re.sub(r'[<>:"/\\|?*]', '-', cache_key)
        return (
            self.cache_dir / f"projection_umap_{safe_key}.joblib",
            self.cache_dir / f"projection_scaler_{safe_key}.joblib",
            self.cache_dir / f"projection_positions_{safe_key}.npz",
        )

    def fit(self, embeddings: np.ndarray, cache_key: str,
            progress_callback: Optional[Callable[[int, int], None]] = None,
            token_ids: Optional[np.ndarray] = None) -> np.ndarray:
        n_samples = embeddings.shape[0]

        self._scaler = StandardScaler()
        scaled_embeddings = self._scaler.fit_transform(embeddings)

        actual_neighbors = min(self.n_neighbors, n_samples - 1)
        if actual_neighbors < 2:
            actual_neighbors = 2

        self._reducer = umap.UMAP(
            n_components=self.n_components,
            n_neighbors=actual_neighbors,
            min_dist=self.min_dist,
            metric=self.metric,
            random_state=self.random_state,
            verbose=progress_callback is not None,
            low_memory=True,
            n_jobs=1,
        )

        _original_stdout = None
        proxy = None
        if progress_callback is not None:
            _original_stdout = sys.stdout
            # Two UMAP phases produce progress output:
            # 1. NN descent: "	 5  /  17" (tab + number / number)
            # 2. Embedding: "completed 45 / 200 epochs"
            _nn_re = re.compile(r"^\s+(\d+)\s+/\s+(\d+)\s*$")
            _epoch_re = re.compile(r"completed\s+(\d+)\s*/\s*(\d+)\s+epochs")

            class _StdoutProxy:
                def __init__(self, original, callback):
                    self._original = original
                    self._callback = callback
                    self._buf = ""
                    self._last_n = 0
                    self._last_total = 0
                    self._phase = "neighbors"

                def write(self, text):
                    self._original.write(text)
                    if self._callback:
                        self._buf += text
                        while "\n" in self._buf:
                            line, self._buf = self._buf.split("\n", 1)
                            # Check epoch pattern first (more specific)
                            m = _epoch_re.search(line)
                            if m:
                                self._last_n = int(m.group(1))
                                self._last_total = int(m.group(2))
                                self._phase = "epochs"
                                self._callback(self._last_n, self._last_total, "epoch")
                                continue
                            # Then check NN descent pattern
                            m = _nn_re.search(line)
                            if m:
                                self._last_n = int(m.group(1))
                                self._last_total = int(m.group(2))
                                self._callback(self._last_n, self._last_total, "nn")

                def flush(self):
                    self._original.flush()

            proxy = _StdoutProxy(_original_stdout, progress_callback)
            sys.stdout = proxy

        try:
            self._positions = self._reducer.fit_transform(scaled_embeddings)
        finally:
            if proxy is not None:
                if proxy._last_total > 0 and proxy._last_n < proxy._last_total:
                    progress_callback(proxy._last_total, proxy._last_total, proxy._phase)
                sys.stdout = _original_stdout

        self._cache_key = cache_key
        self._token_ids = token_ids
        self._save_cache(cache_key)
        return self._positions

    def transform(self, embeddings: np.ndarray) -> np.ndarray:
        if self._reducer is None or self._scaler is None:
            raise RuntimeError("UMAP projection not fitted. Call fit() or load() first.")
        scaled_embeddings = self._scaler.transform(embeddings)
        return self._reducer.transform(scaled_embeddings)

    def load(self, cache_key: str) -> bool:
        umap_path, scaler_path, positions_path = self._get_cache_paths(cache_key)
        if not (umap_path.exists() and scaler_path.exists() and positions_path.exists()):
            return False

        try:
            self._reducer = joblib.load(umap_path)
            self._scaler = joblib.load(scaler_path)
            data = np.load(positions_path, allow_pickle=True)
            self._positions = data["positions_3d"]
            self._token_ids = data.get("token_ids", None)
            self._cache_key = cache_key
            return True
        except Exception as exc:
            logger.warning("Failed to load UMAP projection cache: %s", exc)
            return False

    def is_fitted(self, cache_key: str) -> bool:
        if self._cache_key == cache_key and self._positions is not None:
            return True
        umap_path, scaler_path, positions_path = self._get_cache_paths(cache_key)
        return umap_path.exists() and scaler_path.exists() and positions_path.exists()

    def get_positions(self) -> Optional[np.ndarray]:
        return self._positions

    def get_token_ids(self) -> Optional[np.ndarray]:
        return self._token_ids

    def _save_cache(self, cache_key: str) -> None:
        if self._reducer is None or self._scaler is None or self._positions is None:
            return
        umap_path, scaler_path, positions_path = self._get_cache_paths(cache_key)

        try:
            joblib.dump(self._reducer, umap_path)
            joblib.dump(self._scaler, scaler_path)
            save_data = {"positions_3d": self._positions}
            if self._token_ids is not None:
                save_data["token_ids"] = self._token_ids
            np.savez_compressed(positions_path, **save_data)
        except (PermissionError, OSError) as exc:
            logger.error("Failed to save UMAP projection cache: %s", exc)
            raise


__all__ = ["UMAPProjection"]
