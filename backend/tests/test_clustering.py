"""
Tests for the clustering service.
"""
import sys
sys.path.insert(0, '/app')

import numpy as np
from services.clustering import ClusteringService, cluster_embeddings


def test_clustering_service_initialization():
    """Test clustering service initializes correctly."""
    service = ClusteringService(eps=0.5, min_samples=3)
    assert service.eps == 0.5
    assert service.min_samples == 3


def test_clustering_service_fit_predict():
    """Test basic clustering."""
    service = ClusteringService(eps=0.5, min_samples=2)
    
    # Create two distinct clusters
    cluster1 = np.random.randn(10, 5) + [1, 1, 1, 1, 1]
    cluster2 = np.random.randn(10, 5) - [1, 1, 1, 1, 1]
    data = np.vstack([cluster1, cluster2])
    
    labels = service.fit_predict(data)
    
    assert len(labels) == 20
    assert service.is_fitted


def test_cluster_embeddings_function():
    """Test convenience function."""
    # Create test embeddings
    embeddings = [
        [1.0, 1.0, 1.0],
        [1.1, 1.1, 1.1],
        [1.2, 1.2, 1.2],
        [-1.0, -1.0, -1.0],
        [-1.1, -1.1, -1.1],
    ]
    
    labels, probabilities = cluster_embeddings(embeddings, min_cluster_size=2)
    
    assert len(labels) == 5
    assert labels is not None
    # Should find at least 2 clusters (or 1 if they merge)


def test_clustering_with_insufficient_data():
    """Test clustering with too few points."""
    service = ClusteringService(eps=0.5, min_samples=3)
    
    # Only 2 points, can't form cluster with min_samples=3
    data = np.array([[1.0, 1.0], [2.0, 2.0]])
    
    labels = service.fit_predict(data)
    
    # All should be noise (-1) or single cluster
    assert len(labels) == 2


def test_clustering_stats():
    """Test cluster statistics."""
    service = ClusteringService(eps=1.0, min_samples=1)
    
    # Simple 2-cluster data
    cluster1 = np.random.randn(5, 3) + [5, 5, 5]
    cluster2 = np.random.randn(5, 3) - [5, 5, 5]
    data = np.vstack([cluster1, cluster2])
    
    service.fit_predict(data)
    stats = service.get_cluster_stats()
    
    assert "n_clusters" in stats
    assert "n_noise_points" in stats
    assert isinstance(stats["n_clusters"], int)


if __name__ == "__main__":
    test_clustering_service_initialization()
    test_clustering_service_fit_predict()
    test_cluster_embeddings_function()
    test_clustering_with_insufficient_data()
    test_clustering_stats()
    print("All clustering tests passed!")
