"""Projection providers and registry."""

from .base import ProjectionProvider
from .pca import PCAProjection
from .umap import UMAPProjection
from .mock import MockProjection
from .registry import ProjectionRegistry

__all__ = [
    "ProjectionProvider",
    "PCAProjection",
    "UMAPProjection",
    "MockProjection",
    "ProjectionRegistry",
]
