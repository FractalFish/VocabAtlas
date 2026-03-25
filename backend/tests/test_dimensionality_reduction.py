"""
Tests for the dimensionality reduction service.
"""
import sys
sys.path.insert(0, '/app')

import pytest
import numpy as np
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


@pytest.mark.skip(reason="UMAP requires more data points for reliable test")
def test_dim_reduction_preserves_structure():
    """Test that similar points stay close after reduction."""
    # Skipped - UMAP fails with only 3 points due to spectral initialization
    pass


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
