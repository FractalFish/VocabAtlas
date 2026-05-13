"""
Dimensionality Reduction Service
UMAP-based reduction from high-dim to 3D for visualization.
"""
import numpy as np
from typing import Optional, List
import umap
from sklearn.preprocessing import StandardScaler
from core.constants import (
    DEFAULT_DIM_REDUCTION_RANDOM_STATE,
    DEFAULT_UMAP_METRIC,
    DEFAULT_UMAP_MIN_DIST,
    DEFAULT_UMAP_N_COMPONENTS,
    DEFAULT_UMAP_N_NEIGHBORS,
)


class DimReductionService:
    """Service for dimensionality reduction using UMAP."""

    def __init__(
        self,
        n_components: int = DEFAULT_UMAP_N_COMPONENTS,
        n_neighbors: int = DEFAULT_UMAP_N_NEIGHBORS,
        min_dist: float = DEFAULT_UMAP_MIN_DIST,
        metric: str = DEFAULT_UMAP_METRIC,
        random_state: int = DEFAULT_DIM_REDUCTION_RANDOM_STATE,
    ):
        """Initialize UMAP reducer.
        
        Args:
            n_components: Target dimensions (3 for 3D visualization)
            n_neighbors: UMAP n_neighbors parameter
            min_dist: UMAP min_dist parameter
            metric: Distance metric
            random_state: Seed for reproducibility
        """
        self.n_components = n_components
        self.n_neighbors = n_neighbors
        self.min_dist = min_dist
        self.metric = metric
        self.random_state = random_state
        self._reducer: Optional[umap.UMAP] = None
        self._scaler = StandardScaler()

    def fit_transform(
        self,
        embeddings: np.ndarray,
        y: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Fit the reducer and transform embeddings.
        
        Args:
            embeddings: High-dimensional embeddings (n_samples, n_features)
            y: Optional labels for supervised dimensionality reduction
            
        Returns:
            Reduced embeddings (n_samples, n_components)
        """
        n_samples = embeddings.shape[0]
        
        # Fallback to PCA for very small datasets to avoid UMAP crashes
        if n_samples < 5:
            from sklearn.decomposition import PCA
            
            # Normalize embeddings identically to UMAP path for consistent scaling
            scaled_embeddings = self._scaler.fit_transform(embeddings)
            
            if n_samples == 1:
                return np.zeros((1, self.n_components))
            
            pca_components = min(n_samples - 1, embeddings.shape[1], self.n_components)
            pca = PCA(n_components=pca_components)
            reduced = pca.fit_transform(scaled_embeddings)
            
            if reduced.shape[1] < self.n_components:
                padded = np.zeros((n_samples, self.n_components))
                padded[:, :reduced.shape[1]] = reduced
                reduced = padded
            return reduced

        # Normalize embeddings
        scaled_embeddings = self._scaler.fit_transform(embeddings)

        # Ensure n_neighbors is valid for the dataset size
        actual_neighbors = min(self.n_neighbors, n_samples - 1)
        if actual_neighbors < 2:
            actual_neighbors = 2

        # Create and fit UMAP reducer
        self._reducer = umap.UMAP(
            n_components=self.n_components,
            n_neighbors=actual_neighbors,
            min_dist=self.min_dist,
            metric=self.metric,
            random_state=self.random_state,
        )

        if y is not None:
            # Supervised reduction (optional)
            return self._reducer.fit_transform(scaled_embeddings, y=y)
        
        return self._reducer.fit_transform(scaled_embeddings)

    def transform(self, embeddings: np.ndarray) -> np.ndarray:
        """Transform new embeddings using fitted reducer.
        
        Args:
            embeddings: New high-dimensional embeddings
            
        Returns:
            Reduced embeddings
        """
        if self._reducer is None:
            raise RuntimeError("Reducer not fitted. Call fit_transform first.")
        
        scaled_embeddings = self._scaler.transform(embeddings)
        return self._reducer.transform(scaled_embeddings)

    def fit(self, embeddings: np.ndarray, y: Optional[np.ndarray] = None) -> None:
        """Fit the reducer without transforming.
        
        Args:
            embeddings: High-dimensional embeddings
            y: Optional labels for supervised fitting
        """
        n_samples = embeddings.shape[0]
        if n_samples < 5:
            # For very small datasets, we do not fit UMAP here.
            # The transform method expects _reducer to be fitted.
            # To keep the API consistent, we do not support `fit` + `transform` for small datasets.
            raise ValueError("Need at least 5 samples to fit UMAP.")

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
        )
        
        self._reducer.fit(scaled_embeddings, y=y)

    @property
    def is_fitted(self) -> bool:
        """Check if reducer is fitted."""
        return self._reducer is not None


def reduce_dimensions(
    embeddings: List[List[float]],
    n_components: int = DEFAULT_UMAP_N_COMPONENTS,
    n_neighbors: int = DEFAULT_UMAP_N_NEIGHBORS,
    min_dist: float = DEFAULT_UMAP_MIN_DIST,
) -> List[List[float]]:
    """Convenience function to reduce embedding dimensions.
    
    Args:
        embeddings: List of embedding vectors
        n_components: Target dimensions (2 or 3)
        n_neighbors: UMAP n_neighbors parameter
        min_dist: UMAP min_dist parameter
        
    Returns:
        List of reduced coordinate vectors
        
    Raises:
        ValueError: If embeddings list is empty
    """
    if not embeddings:
        raise ValueError("Cannot reduce dimensions of empty embeddings list")
    
    embeddings_array = np.array(embeddings)
    
    reducer = DimReductionService(
        n_components=n_components,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
    )
    
    reduced = reducer.fit_transform(embeddings_array)
    return reduced.tolist()


__all__ = ["DimReductionService"]
