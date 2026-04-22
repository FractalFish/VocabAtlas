"""
Tests for the clustering service (HDBSCAN).

Migrated from DBSCAN to sklearn's native HDBSCAN (sklearn >= 1.3).
See ADR-002 (Superseded) and issue #24 for context.
"""
import sys
sys.path.insert(0, '/app')

import numpy as np
import pytest
from services.clustering import ClusteringService, cluster_embeddings


def test_clustering_service_initialization():
    """Test clustering service initializes correctly."""
    service = ClusteringService(min_cluster_size=5, min_samples=3)
    assert service.min_cluster_size == 5
    assert service.min_samples == 3
    assert not service.is_fitted


def test_clustering_service_fit_predict():
    """Test basic clustering finds two distinct groups."""
    service = ClusteringService(min_cluster_size=2, min_samples=2)
    rng = np.random.default_rng(42)

    # Create two well-separated clusters
    cluster1 = rng.normal(size=(10, 5)) + [5, 5, 5, 5, 5]
    cluster2 = rng.normal(size=(10, 5)) - [5, 5, 5, 5, 5]
    data = np.vstack([cluster1, cluster2])

    labels = service.fit_predict(data)

    assert len(labels) == 20
    assert service.is_fitted
    # With well-separated clusters, expect at least one real cluster
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    assert n_clusters >= 1


def test_cluster_embeddings_function():
    """Test convenience function returns labels and probabilities."""
    embeddings = [
        [10.0, 10.0, 10.0],
        [10.1, 10.1, 10.1],
        [10.2, 10.2, 10.2],
        [-10.0, -10.0, -10.0],
        [-10.1, -10.1, -10.1],
        [-10.2, -10.2, -10.2],
    ]

    labels, probabilities = cluster_embeddings(embeddings, min_cluster_size=2, min_samples=2)

    assert len(labels) == 6
    assert labels is not None
    n_clusters = len(set(labels.tolist())) - (1 if -1 in labels else 0)
    assert n_clusters >= 1


def test_cluster_embeddings_returns_real_probabilities():
    """Test that cluster_embeddings returns actual probabilities, not None."""
    embeddings = [
        [1.0, 0.0],
        [1.1, 0.0],
        [1.2, 0.0],
        [-1.0, 0.0],
        [-1.1, 0.0],
        [-1.2, 0.0],
    ]

    labels, probabilities = cluster_embeddings(embeddings, min_cluster_size=2)

    assert probabilities is not None, "HDBSCAN should return real probabilities (not None)"
    assert len(probabilities) == len(embeddings)
    assert all(0.0 <= p <= 1.0 for p in probabilities.tolist()), "All probabilities should be in [0, 1]"


def test_probabilities_property():
    """Test that probabilities property returns per-point membership confidence."""
    service = ClusteringService(min_cluster_size=2, min_samples=2)
    rng = np.random.default_rng(43)

    cluster1 = rng.normal(size=(8, 3)) + [5, 5, 5]
    cluster2 = rng.normal(size=(8, 3)) - [5, 5, 5]
    data = np.vstack([cluster1, cluster2])

    service.fit_predict(data)

    probs = service.probabilities
    assert probs is not None
    assert len(probs) == 16
    assert all(0.0 <= p <= 1.0 for p in probs), "All probabilities must be in [0, 1]"


def test_centroids_property():
    """Test that centroids property returns cluster centroid positions."""
    service = ClusteringService(min_cluster_size=3, min_samples=2)
    rng = np.random.default_rng(44)

    cluster1 = rng.normal(size=(10, 3)) + [10, 10, 10]
    cluster2 = rng.normal(size=(10, 3)) - [10, 10, 10]
    data = np.vstack([cluster1, cluster2])

    labels = service.fit_predict(data)
    n_clusters = len(set(labels.tolist())) - (1 if -1 in labels else 0)

    centroids = service.centroids
    if n_clusters > 0:
        assert centroids is not None
        assert centroids.shape == (n_clusters, 3), \
            f"Expected ({n_clusters}, 3) centroids, got {centroids.shape}"


def test_clustering_with_insufficient_data():
    """Test clustering raises ValueError when min_samples > n_samples.

    Unlike DBSCAN, sklearn's HDBSCAN validates that min_samples <= n_samples
    and raises ValueError rather than silently returning all-noise labels.
    """
    service = ClusteringService(min_cluster_size=5, min_samples=3)

    # Only 2 points — min_samples (3) > n_samples (2) raises ValueError
    data = np.array([[1.0, 1.0], [2.0, 2.0]])

    with pytest.raises(ValueError, match="min_samples"):
        service.fit_predict(data)


def test_clustering_stats():
    """Test cluster statistics include probabilities."""
    service = ClusteringService(min_cluster_size=3, min_samples=2)
    rng = np.random.default_rng(45)

    cluster1 = rng.normal(size=(8, 3)) + [5, 5, 5]
    cluster2 = rng.normal(size=(8, 3)) - [5, 5, 5]
    data = np.vstack([cluster1, cluster2])

    service.fit_predict(data)
    stats = service.get_cluster_stats()

    assert "n_clusters" in stats
    assert "n_noise_points" in stats
    assert "probabilities" in stats, "Stats should include HDBSCAN probabilities"
    assert isinstance(stats["n_clusters"], int)
    assert isinstance(stats["probabilities"], list)
    assert len(stats["probabilities"]) == 16


def test_predict_new_points():
    """Test that predict() assigns new points to nearest centroid.

    Note: sklearn HDBSCAN doesn't expose approximate_predict(), so we use
    nearest-centroid assignment via pairwise_distances_argmin.
    """
    service = ClusteringService(min_cluster_size=3, min_samples=2)
    rng = np.random.default_rng(46)

    # Fit on two well-separated clusters
    cluster1 = rng.normal(size=(15, 3)) + [8, 8, 8]
    cluster2 = rng.normal(size=(15, 3)) - [8, 8, 8]
    train_data = np.vstack([cluster1, cluster2])
    labels = service.fit_predict(train_data)
    n_clusters = len(set(labels.tolist())) - (1 if -1 in labels else 0)

    if n_clusters == 0:
        pytest.skip("No clusters found — cannot test predict with no centroids")

    # Predict new points close to each cluster center
    new_points = np.array([
        [8.1, 8.1, 8.1],
        [-8.1, -8.1, -8.1],
    ])

    new_labels = service.predict(new_points)
    assert len(new_labels) == 2
    # The two new points should map to different cluster indices
    if n_clusters >= 2:
        assert new_labels[0] != new_labels[1], "Points from different clusters should get different labels"


def test_predict_marks_far_points_as_noise():
    """Test that points far from known centroids are labeled as noise (-1)."""
    service = ClusteringService(min_cluster_size=3, min_samples=2)
    rng = np.random.default_rng(47)

    cluster1 = rng.normal(size=(20, 3)) + [8, 8, 8]
    cluster2 = rng.normal(size=(20, 3)) - [8, 8, 8]
    train_data = np.vstack([cluster1, cluster2])

    labels = service.fit_predict(train_data)
    n_clusters = len(set(labels.tolist())) - (1 if -1 in labels else 0)
    if n_clusters == 0:
        pytest.skip("No clusters found — cannot test noise assignment")

    far_points = np.array([
        [1000.0, 1000.0, 1000.0],
        [-1000.0, -1000.0, -1000.0],
    ])

    predicted = service.predict(far_points)
    assert all(label == -1 for label in predicted), "Far points should be marked as noise"


def test_empty_embeddings_raises():
    """Test that empty embeddings raise ValueError."""
    with pytest.raises(ValueError, match="Cannot cluster empty"):
        cluster_embeddings([])


if __name__ == "__main__":
    test_clustering_service_initialization()
    test_clustering_service_fit_predict()
    test_cluster_embeddings_function()
    test_cluster_embeddings_returns_real_probabilities()
    test_probabilities_property()
    test_centroids_property()
    test_clustering_with_insufficient_data()
    test_clustering_stats()
    test_predict_new_points()
    test_predict_marks_far_points_as_noise()
    test_empty_embeddings_raises()
    print("All tests passed!")
