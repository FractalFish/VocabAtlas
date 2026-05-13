from abc import ABC, abstractmethod
from typing import Optional

import numpy as np


class ProjectionProvider(ABC):
    """Abstract base for dimensionality reduction methods."""

    PROJECTION_LABEL: str = ""

    @abstractmethod
    def fit(self, embeddings: np.ndarray, cache_key: str) -> np.ndarray:
        """Fit on embeddings and return 3D positions."""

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
