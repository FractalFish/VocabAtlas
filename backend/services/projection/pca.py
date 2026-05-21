import logging
import os
import re
from pathlib import Path
from typing import Optional, Tuple

import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from core.constants import CACHE_APP_NAME, DEFAULT_UMAP_N_COMPONENTS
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


class PCAProjection(ProjectionProvider):
    """PCA-based projection provider."""

    PROJECTION_LABEL = "PCA"

    PARAMETER_SCHEMA = [
        {
            "key": "n_components",
            "label": "Components",
            "type": "int",
            "min": 1,
            "max": 3,
            "step": 1,
            "default": 3,
            "hint": "Number of principal components to retain",
        },
    ]

    def __init__(
        self,
        n_components: int = DEFAULT_UMAP_N_COMPONENTS,
        cache_dir: Optional[Path] = None,
    ) -> None:
        self.n_components = n_components
        self.cache_dir = cache_dir or _get_default_cache_dir()

        self._reducer: Optional[PCA] = None
        self._scaler: Optional[StandardScaler] = None
        self._positions: Optional[np.ndarray] = None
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
            self.cache_dir / f"projection_pca_{safe_key}.joblib",
            self.cache_dir / f"projection_scaler_{safe_key}.joblib",
            self.cache_dir / f"projection_positions_{safe_key}.npz",
        )

    def fit(self, embeddings: np.ndarray, cache_key: str,
            progress_callback = None, token_ids = None) -> np.ndarray:
        self._scaler = StandardScaler()
        scaled_embeddings = self._scaler.fit_transform(embeddings)

        n_components = min(self.n_components, embeddings.shape[1])
        self._reducer = PCA(n_components=n_components)
        reduced = self._reducer.fit_transform(scaled_embeddings)

        if reduced.shape[1] < self.n_components:
            padded = np.zeros((reduced.shape[0], self.n_components))
            padded[:, : reduced.shape[1]] = reduced
            reduced = padded

        self._positions = reduced
        self._cache_key = cache_key
        self._save_cache(cache_key)
        return self._positions

    def transform(self, embeddings: np.ndarray) -> np.ndarray:
        if self._reducer is None or self._scaler is None:
            raise RuntimeError("PCA projection not fitted. Call fit() or load() first.")

        scaled_embeddings = self._scaler.transform(embeddings)
        reduced = self._reducer.transform(scaled_embeddings)

        if reduced.shape[1] < self.n_components:
            padded = np.zeros((reduced.shape[0], self.n_components))
            padded[:, : reduced.shape[1]] = reduced
            reduced = padded
        return reduced

    def load(self, cache_key: str) -> bool:
        pca_path, scaler_path, positions_path = self._get_cache_paths(cache_key)
        if not (pca_path.exists() and scaler_path.exists() and positions_path.exists()):
            return False

        try:
            self._reducer = joblib.load(pca_path)
            self._scaler = joblib.load(scaler_path)
            data = np.load(positions_path, allow_pickle=True)
            self._positions = data["positions_3d"]
            self._cache_key = cache_key
            return True
        except Exception as exc:
            logger.warning("Failed to load PCA projection cache: %s", exc)
            return False

    def is_fitted(self, cache_key: str) -> bool:
        if self._cache_key == cache_key and self._positions is not None:
            return True
        pca_path, scaler_path, positions_path = self._get_cache_paths(cache_key)
        return pca_path.exists() and scaler_path.exists() and positions_path.exists()

    def get_positions(self) -> Optional[np.ndarray]:
        return self._positions

    def _save_cache(self, cache_key: str) -> None:
        if self._reducer is None or self._scaler is None or self._positions is None:
            return
        pca_path, scaler_path, positions_path = self._get_cache_paths(cache_key)

        try:
            joblib.dump(self._reducer, pca_path)
            joblib.dump(self._scaler, scaler_path)
            np.savez_compressed(positions_path, positions_3d=self._positions)
        except (PermissionError, OSError) as exc:
            logger.error("Failed to save PCA projection cache: %s", exc)
            raise


__all__ = ["PCAProjection"]
