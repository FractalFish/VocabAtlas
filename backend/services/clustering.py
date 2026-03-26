"""
Clustering Service
DBSCAN-based density clustering for macro-nodes.
Uses sklearn's DBSCAN as hdbscan requires complex compilation.
"""
import numpy as np
from typing import Optional, List
from sklearn.cluster import DBSCAN


class ClusteringService:
    """Service for density-based clustering using DBSCAN."""

    def __init__(
        self,
        eps: float = 0.5,
        min_samples: int = 5,
        metric: str = "euclidean",
    ):
        """Initialize DBSCAN clusterer.
        
        Args:
            eps: Maximum distance between two samples to be in same neighborhood
            min_samples: Minimum number of samples in a neighborhood for a core point
            metric: Distance metric
        """
        self.eps = eps
        self.min_samples = min_samples
        self.metric = metric
        self._clusterer: Optional[DBSCAN] = None

    def fit_predict(self, embeddings: np.ndarray) -> np.ndarray:
        """Fit clusterer and predict cluster labels.
        
        Args:
            embeddings: Embedded data points (n_samples, n_features)
            
        Returns:
            Cluster labels (n_samples,)
        """
        self._clusterer = DBSCAN(
            eps=self.eps,
            min_samples=self.min_samples,
            metric=self.metric,
        )
        
        return self._clusterer.fit_predict(embeddings)

    def fit(self, embeddings: np.ndarray) -> None:
        """Fit clusterer without predicting.
        
        Args:
            embeddings: Embedded data points
        """
        self._clusterer = DBSCAN(
            eps=self.eps,
            min_samples=self.min_samples,
            metric=self.metric,
        )
        
        self._clusterer.fit(embeddings)

    def predict(self, embeddings: np.ndarray) -> np.ndarray:
        """Predict clusters for new data.
        
        Args:
            embeddings: New embedded data points
            
        Returns:
            Cluster labels
        """
        if self._clusterer is None:
            raise RuntimeError("Clusterer not fitted. Call fit_predict first.")
        
        # DBSCAN doesn't have predict, use fit_predict for new data
        return self._clusterer.fit_predict(embeddings)

    def get_cluster_stats(self) -> dict:
        """Get statistics about the clustering.
        
        Returns:
            Dictionary with cluster statistics
        """
        if self._clusterer is None:
            raise RuntimeError("Clusterer not fitted.")

        labels = self._clusterer.labels_
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        n_noise = (labels == -1).sum()

        return {
            "n_clusters": n_clusters,
            "n_noise_points": int(n_noise),
            "cluster_sizes": {
                int(label): int((labels == label).sum())
                for label in set(labels)
                if label != -1
            },
        }

    @property
    def is_fitted(self) -> bool:
        """Check if clusterer is fitted."""
        return self._clusterer is not None

    @property
    def labels(self) -> Optional[np.ndarray]:
        """Get cluster labels from last fit."""
        if self._clusterer is None:
            return None
        return self._clusterer.labels_


def cluster_embeddings(
    embeddings: List[List[float]],
    min_cluster_size: int = 5,
    min_samples: int = 5,
) -> tuple[np.ndarray, Optional[np.ndarray]]:
    """Convenience function to cluster embeddings.
    
    Args:
        embeddings: List of embedding vectors
        min_cluster_size: Minimum cluster size (used as min_samples for DBSCAN)
        min_samples: Minimum samples parameter
        
    Returns:
        Tuple of (labels, probabilities)
        
    Raises:
        ValueError: If embeddings list is empty
    """
    if not embeddings:
        raise ValueError("Cannot cluster empty embeddings list")
    
    embeddings_array = np.array(embeddings)
    
    # DBSCAN eps parameter - adjust based on data density
    # Smaller = more clusters, Larger = fewer clusters
    eps = 0.5 * (1 + np.log(min_cluster_size))
    
    clusterer = ClusteringService(
        eps=eps,
        min_samples=min_samples,
    )
    
    labels = clusterer.fit_predict(embeddings_array)
    
    # DBSCAN doesn't provide probabilities like HDBSCAN
    return labels, None


__all__ = ["ClusteringService", "cluster_embeddings"]
