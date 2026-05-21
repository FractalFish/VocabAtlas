from abc import ABC, abstractmethod
from typing import Optional, Callable

import numpy as np


class ProjectionProvider(ABC):
    """Abstract base for dimensionality reduction methods."""

    PROJECTION_LABEL: str = ""

    @abstractmethod
    def fit(self, embeddings: np.ndarray, cache_key: str,
            progress_callback: Optional[Callable[..., None]] = None,
            token_ids: Optional[np.ndarray] = None) -> np.ndarray:
        """Fit on embeddings and return 3D positions.
        
        Args:
            embeddings: Input embeddings array
            cache_key: Cache key for this model+configuration
            progress_callback: Optional callback(epoch, total_epochs) for progress
            token_ids: Optional token ID array for cache persistence
        """

    @abstractmethod
    def transform(self, embeddings: np.ndarray) -> np.ndarray:
        """Transform new embeddings into fitted space."""

    @abstractmethod
    def load(self, cache_key: str) -> bool:
        """Load from disk cache."""

    @abstractmethod
    def is_fitted(self, cache_key: str) -> bool:
        """Check if fitted for this cache key."""

    @abstractmethod
    def get_positions(self) -> Optional[np.ndarray]:
        """Return fitted positions if available."""

    def get_token_ids(self) -> Optional[np.ndarray]:
        """Return stored token IDs from cache, or None if unavailable."""
        return None
