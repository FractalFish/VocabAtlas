from typing import Optional

import numpy as np

from .base import ProjectionProvider


class MockProjection(ProjectionProvider):
    """Mock projection provider for testing."""

    PROJECTION_LABEL = "Mock"

    def __init__(self) -> None:
        self._positions: Optional[np.ndarray] = None
        self._cache_key: Optional[str] = None

    def fit(self, embeddings: np.ndarray, cache_key: str,
            progress_callback = None, token_ids = None) -> np.ndarray:
        n_samples = embeddings.shape[0]
        base = np.arange(n_samples, dtype=np.float32)
        positions = np.stack([base, base * 0.5, -base], axis=1)
        self._positions = positions
        self._cache_key = cache_key
        return positions

    def transform(self, embeddings: np.ndarray) -> np.ndarray:
        if self._positions is None:
            raise RuntimeError("Mock projection not fitted. Call fit() first.")
        n_samples = embeddings.shape[0]
        base = np.arange(n_samples, dtype=np.float32)
        return np.stack([base, base * 0.5, -base], axis=1)

    def load(self, cache_key: str) -> bool:
        return False

    def is_fitted(self, cache_key: str) -> bool:
        return self._cache_key == cache_key and self._positions is not None

    def get_positions(self) -> Optional[np.ndarray]:
        return self._positions


__all__ = ["MockProjection"]
