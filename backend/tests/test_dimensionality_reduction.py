"""
Tests for the dimensionality reduction service.
"""
import sys
sys.path.insert(0, '/app')

import pytest  # type: ignore[reportMissingImports]
import numpy as np  # type: ignore[reportMissingImports]
from services.dimensionality_reduction import DimReductionService, reduce_dimensions


def test_dim_reduction_service_initialization():
    """Test dimensionality reduction service initializes correctly."""
    service = DimReductionService(n_components=3, n_neighbors=10, min_dist=0.2)
    assert service.n_components == 3
    assert service.n_neighbors == 10
    assert service.min_dist == 0.2


def test_dim_reduction_service_fit_transform():
    """Test basic dimensionality reduction."""
    service = DimReductionService(n_components=3, n_neighbors=5)
    
    # Create test data with 10 points in 50D
    data = np.random.randn(10, 50)
    
    reduced = service.fit_transform(data)
    
    assert reduced.shape == (10, 3)
    assert service.is_fitted


def test_reduce_dimensions_function():
    """Test convenience function."""
    # Create test embeddings
    embeddings = [
        [1.0] * 100,
        [1.1] * 100,
        [1.2] * 100,
        [-1.0] * 100,
        [-1.1] * 100,
    ]
    
    result = reduce_dimensions(embeddings, n_components=3, n_neighbors=3)
    
    assert len(result) == 5
    assert all(len(coord) == 3 for coord in result)


def test_dim_reduction_2d():
    """Test reduction to 2D."""
    service = DimReductionService(n_components=2, n_neighbors=3)
    
    data = np.random.randn(8, 20)
    reduced = service.fit_transform(data)
    
    assert reduced.shape == (8, 2)


def test_dim_reduction_preserves_structure():
    """Test that similar points stay close after reduction."""
    # Build two clearly separated clusters with deterministic structure.
    base1 = np.full(50, 5.0)
    base2 = np.full(50, -5.0)
    offsets = np.linspace(-0.4, 0.4, 10)

    cluster1 = np.array([base1 + np.r_[o, o, o, np.zeros(47)] for o in offsets])
    cluster2 = np.array([base2 + np.r_[o, -o, o, np.zeros(47)] for o in offsets])

    data = np.vstack([cluster1, cluster2])
    embeddings = data.tolist()

    reduced = np.asarray(reduce_dimensions(embeddings, n_components=3, n_neighbors=5))

    cluster1_reduced = reduced[:10]
    cluster2_reduced = reduced[10:]

    center1 = cluster1_reduced.mean(axis=0)
    center2 = cluster2_reduced.mean(axis=0)

    center_distance = np.linalg.norm(center1 - center2)
    intra1 = np.mean(np.linalg.norm(cluster1_reduced - center1, axis=1))
    intra2 = np.mean(np.linalg.norm(cluster2_reduced - center2, axis=1))

    assert center_distance > max(intra1, intra2), "Clusters should remain separable after reduction"

    for point in cluster1_reduced:
        assert np.linalg.norm(point - center1) < np.linalg.norm(point - center2), "Cluster 1 structure not preserved"

    for point in cluster2_reduced:
        assert np.linalg.norm(point - center2) < np.linalg.norm(point - center1), "Cluster 2 structure not preserved"


def test_dim_reduction_small_dataset_fallback():
    """Test fallback to PCA when there are fewer than 5 samples."""
    service = DimReductionService(n_components=3, n_neighbors=5)
    
    # 1 sample (returns zero vector)
    data_1 = np.random.randn(1, 50)
    reduced_1 = service.fit_transform(data_1)
    assert reduced_1.shape == (1, 3)
    assert np.all(reduced_1 == 0)
    
    # 2 samples
    data_2 = np.random.randn(2, 50)
    reduced_2 = service.fit_transform(data_2)
    assert reduced_2.shape == (2, 3)
    
    # 4 samples
    data_4 = np.random.randn(4, 50)
    reduced_4 = service.fit_transform(data_4)
    assert reduced_4.shape == (4, 3)


def test_reduce_dimensions_list_input():
    """Test function accepts list input."""
    embeddings = [[1.0, 2.0, 3.0, 4.0, 5.0]] * 5
    
    result = reduce_dimensions(embeddings, n_components=2)
    
    assert len(result) == 5
    assert all(len(coord) == 2 for coord in result)


if __name__ == "__main__":
    test_dim_reduction_service_initialization()
    test_dim_reduction_service_fit_transform()
    test_reduce_dimensions_function()
    test_dim_reduction_2d()
    test_dim_reduction_preserves_structure()
    test_reduce_dimensions_list_input()
    print("All dimensionality reduction tests passed!")
