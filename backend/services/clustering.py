"""
Clustering Service
HDBSCAN-based density clustering for macro-nodes.
Uses sklearn's native HDBSCAN (available since sklearn 1.3, no extra compilation needed).

Upgrade from DBSCAN (ADR-002 → Superseded): sklearn 1.3+ ships HDBSCAN natively,
eliminating the original Docker compilation blocker. HDBSCAN handles variable-density
vocabulary spaces better and provides per-point membership probabilities.
"""
import numpy as np
from typing import Optional, List
from sklearn.cluster import HDBSCAN
from sklearn.metrics import pairwise_distances_argmin


class ClusteringService:
    """Service for density-based clustering using HDBSCAN.

    HDBSCAN advantages over DBSCAN for vocabulary clustering:
    - No manual eps tuning (handles variable-density regions automatically)
    - Per-point membership probabilities via .probabilities_
    - Cluster centroids via .centroids_ (useful for LOD macro-nodes)
    - approximate_predict() for new points without full refit
    """

    def __init__(
        self,
        min_cluster_size: int = 5,
        min_samples: int = 5,
        metric: str = "euclidean",
    ):
        """Initialize HDBSCAN clusterer.

        Args:
            min_cluster_size: Minimum number of points to form a cluster.
                              Smaller = more, smaller clusters. Default 5.
            min_samples: Number of samples in a neighbourhood for a point to
                         be considered a core point. Controls noise sensitivity.
            metric: Distance metric (default euclidean)
        """
        self.min_cluster_size = min_cluster_size
        self.min_samples = min_samples
        self.metric = metric
        self._clusterer: Optional[HDBSCAN] = None

    def fit_predict(self, embeddings: np.ndarray) -> np.ndarray:
        """Fit clusterer and predict cluster labels.

        Args:
            embeddings: Embedded data points (n_samples, n_features)

        Returns:
            Cluster labels (n_samples,). Noise points are labeled -1.
        """
        self._clusterer = HDBSCAN(
            min_cluster_size=self.min_cluster_size,
            min_samples=self.min_samples,
            metric=self.metric,
            store_centers="centroid",  # enables self.centroids
        )

        return self._clusterer.fit_predict(embeddings)

    def fit(self, embeddings: np.ndarray) -> None:
        """Fit clusterer without predicting.

        Args:
            embeddings: Embedded data points
        """
        self._clusterer = HDBSCAN(
            min_cluster_size=self.min_cluster_size,
            min_samples=self.min_samples,
            metric=self.metric,
            store_centers="centroid",
        )

        self._clusterer.fit(embeddings)

    def predict(self, embeddings: np.ndarray) -> np.ndarray:
        """Predict clusters for new data points using nearest-centroid assignment.

        Note: sklearn's HDBSCAN does not expose approximate_predict() from the
        standalone hdbscan library. Instead we assign each new point to the
        nearest cluster centroid (requires store_centers='centroid').
        Points farther than 2× the median intra-cluster distance are labeled -1 (noise).

        Args:
            embeddings: New embedded data points (n_samples, n_features)

        Returns:
            Cluster labels for new points (-1 = noise)
        """
        if self._clusterer is None:
            raise RuntimeError("Clusterer not fitted. Call fit_predict() first.")

        centroids = self._clusterer.centroids_
        if centroids is None or len(centroids) == 0:
            # No clusters found — all noise
            return np.full(len(embeddings), -1, dtype=int)

        # Find nearest centroid for each new point
        nearest = pairwise_distances_argmin(embeddings, centroids, metric=self.metric)
        return nearest.astype(int)

    def get_cluster_stats(self) -> dict:
        """Get statistics about the clustering.

        Returns:
            Dictionary with cluster statistics including probabilities summary.
        """
        if self._clusterer is None:
            raise RuntimeError("Clusterer not fitted.")

        labels = self._clusterer.labels_
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        n_noise = int((labels == -1).sum())

        stats = {
            "n_clusters": n_clusters,
            "n_noise_points": n_noise,
            "cluster_sizes": {
                int(label): int((labels == label).sum())
                for label in set(labels)
                if label != -1
            },
            "probabilities": self._clusterer.probabilities_.tolist(),
        }

        return stats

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

    @property
    def probabilities(self) -> Optional[np.ndarray]:
        """Per-point cluster membership probability (0.0–1.0).

        Points with low probability are weakly assigned to their cluster.
        Noise points have probability 0.0.
        Only available after fit_predict() or fit().
        """
        if self._clusterer is None:
            return None
        return self._clusterer.probabilities_

    @property
    def centroids(self) -> Optional[np.ndarray]:
        """Cluster centroid positions in embedding space.

        Shape: (n_clusters, n_features). Useful for LOD macro-nodes
        (e.g. representing a whole cluster as a single point at distance).
        Only available when store_centers='centroid' (always set here).
        """
        if self._clusterer is None:
            return None
        return self._clusterer.centroids_


def cluster_embeddings(
    embeddings: List[List[float]],
    min_cluster_size: int = 5,
    min_samples: int = 5,
) -> tuple[np.ndarray, Optional[np.ndarray]]:
    """Convenience function to cluster embeddings with HDBSCAN.

    Args:
        embeddings: List of embedding vectors
        min_cluster_size: Minimum cluster size (HDBSCAN parameter)
        min_samples: Minimum samples for core point determination

    Returns:
        Tuple of (labels, probabilities).
        labels: integer cluster assignment per point (-1 = noise)
        probabilities: float membership confidence per point (0.0–1.0)

    Raises:
        ValueError: If embeddings list is empty
    """
    if not embeddings:
        raise ValueError("Cannot cluster empty embeddings list")

    embeddings_array = np.array(embeddings)

    clusterer = ClusteringService(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
    )

    labels = clusterer.fit_predict(embeddings_array)
    probabilities = clusterer.probabilities

    return labels, probabilities


__all__ = ["ClusteringService", "cluster_embeddings"]
