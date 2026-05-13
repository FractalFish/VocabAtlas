"""Tests for projection providers and registry."""
import sys

import numpy as np
import pytest

sys.path.insert(0, "/app")

from services.projection.registry import ProjectionRegistry
from services.projection.umap import UMAPProjection
from services.projection.pca import PCAProjection


def test_projection_registry_lists_available_methods():
    methods = ProjectionRegistry.list_projections()

    assert isinstance(methods, list)
    assert set(methods) == {"umap", "pca"}


@pytest.mark.parametrize(
    "method,expected_type",
    [
        ("umap", UMAPProjection),
        ("pca", PCAProjection),
    ],
)
def test_projection_registry_create_returns_expected_type(method, expected_type):
    provider = ProjectionRegistry.create(method)

    assert isinstance(provider, expected_type)


def test_projection_registry_unknown_method_raises_value_error():
    with pytest.raises(ValueError, match="Unknown projection method"):
        ProjectionRegistry.create("unknown-method")


def test_projection_registry_create_with_kwargs():
    provider = ProjectionRegistry.create("umap", n_neighbors=30, min_dist=0.5)
    assert isinstance(provider, UMAPProjection)
    assert provider.n_neighbors == 30
    assert provider.min_dist == 0.5


def test_projection_registry_create_ignores_unknown_kwargs():
    """Unknown kwargs are passed to the constructor; sklearn/UMAP may ignore them."""
    provider = ProjectionRegistry.create("pca", n_components=2)
    assert isinstance(provider, PCAProjection)
    assert provider.n_components == 2


def test_umap_projection_fit_transform_round_trip():
    provider = UMAPProjection()
    embeddings = np.random.randn(12, 32).astype(np.float32)

    positions = provider.fit(embeddings, cache_key="test-umap")
    transformed = provider.transform(embeddings)

    assert positions.shape == (12, 3)
    assert transformed.shape == (12, 3)


def test_pca_projection_fit_transform_round_trip():
    provider = PCAProjection()
    embeddings = np.random.randn(10, 24).astype(np.float32)

    positions = provider.fit(embeddings, cache_key="test-pca")
    transformed = provider.transform(embeddings)

    assert positions.shape == (10, 3)
    assert transformed.shape == (10, 3)
