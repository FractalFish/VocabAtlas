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
from sklearn.metrics import pairwise_distances_argmin, pairwise_distances
from core.constants import (
    DEFAULT_CLUSTER_METRIC,
    DEFAULT_MIN_CLUSTER_SIZE,
    DEFAULT_MIN_SAMPLES,
)


class ClusteringService:
    """Service for density-based clustering using HDBSCAN.

    HDBSCAN advantages over DBSCAN for vocabulary clustering:
    - No manual eps tuning (handles variable-density regions automatically)
    - Per-point membership probabilities via .probabilities_
    - Cluster centroids via .centroids_ (useful for LOD macro-nodes)
    - Predicts new points via nearest-centroid assignment
    """

    def __init__(
        self,
        min_cluster_size: int = DEFAULT_MIN_CLUSTER_SIZE,
        min_samples: int = DEFAULT_MIN_SAMPLES,
        metric: str = DEFAULT_CLUSTER_METRIC,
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
        self._cluster_distance_thresholds: Optional[np.ndarray] = None

    def _compute_cluster_distance_thresholds(self, embeddings: np.ndarray, labels: np.ndarray) -> None:
        """Compute per-cluster distance thresholds used for predict() noise handling.

        Threshold for each cluster is 2x the median distance of training members to
        their centroid. Points farther than this threshold are marked as noise (-1).
        """
        if self._clusterer is None or self._clusterer.centroids_ is None:
            self._cluster_distance_thresholds = None
            return

        centroids = self._clusterer.centroids_
        if len(centroids) == 0:
            self._cluster_distance_thresholds = None
            return

        thresholds = np.full(len(centroids), np.inf, dtype=float)
        all_distances = pairwise_distances(embeddings, centroids, metric=self.metric)

        for cluster_id in range(len(centroids)):
            members = labels == cluster_id
            if not np.any(members):
                continue

            member_distances = all_distances[members, cluster_id]
            median_distance = float(np.median(member_distances))
            thresholds[cluster_id] = max(median_distance * 2.0, 1e-12)

        self._cluster_distance_thresholds = thresholds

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

        labels = self._clusterer.fit_predict(embeddings)
        self._compute_cluster_distance_thresholds(embeddings, labels)
        return labels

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
        self._compute_cluster_distance_thresholds(embeddings, self._clusterer.labels_)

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
        nearest = nearest.astype(int)

        if self._cluster_distance_thresholds is None:
            return nearest

        # Mark points too far from their nearest centroid as noise.
        distances = pairwise_distances(embeddings, centroids, metric=self.metric)
        nearest_distances = distances[np.arange(len(embeddings)), nearest]
        thresholds = self._cluster_distance_thresholds[nearest]

        labels = nearest.copy()
        labels[nearest_distances > thresholds] = -1
        return labels.astype(int)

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
