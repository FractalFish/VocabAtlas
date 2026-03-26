from pydantic import BaseModel, Field
from typing import Optional


class EmbeddingRequest(BaseModel):
    """Request model for generating embeddings."""
    text: str = Field(..., description="Text to embed")
    model_provider: Optional[str] = Field(default="llama-cpp", description="Model provider: 'llama-cpp' or 'huggingface'")


class EmbeddingResponse(BaseModel):
    """Response model for embedding generation."""
    embedding: list[float]
    model: str
    provider: str
    dimensions: int


class ClusterRequest(BaseModel):
    """Request model for clustering embeddings."""
    embeddings: list[list[float]] = Field(..., description="List of embedding vectors")
    min_cluster_size: Optional[int] = Field(default=5, description="Minimum cluster size for DBSCAN")
    min_samples: Optional[int] = Field(default=5, description="Minimum samples for DBSCAN")


class ClusterResponse(BaseModel):
    """Response model for clustering results."""
    labels: list[int]
    probabilities: Optional[list[float]]
    num_clusters: int
    num_noise: int


class DimensionalityReductionRequest(BaseModel):
    """Request model for dimensionality reduction."""
    embeddings: list[list[float]] = Field(..., description="List of embedding vectors")
    n_components: Optional[int] = Field(default=2, description="Number of components (2 or 3)")
    n_neighbors: Optional[int] = Field(default=15, description="Number of neighbors for UMAP")
    min_dist: Optional[float] = Field(default=0.1, description="Minimum distance for UMAP")


class DimensionalityReductionResponse(BaseModel):
    """Response model for dimensionality reduction results."""
    coordinates: list[list[float]]
    n_components: int
    original_dimensions: int
    reduced_dimensions: int


class HealthResponse(BaseModel):
    """Response model for health check."""
    status: str
    model_loaded: bool
    provider: Optional[str]


# ==================== LOD (Level-of-Detail) Models ====================

class LODLevel(BaseModel):
    """Configuration for a single LOD level."""
    distance: float = Field(..., description="Camera distance threshold in world units")
    point_size: float = Field(..., description="Point/sphere size at this detail level")
    segments: Optional[int] = Field(default=None, description="Sphere segments (high detail only)")
    use_instancing: bool = Field(default=False, description="Use instanced rendering at this level")


class LODConfig(BaseModel):
    """Full LOD configuration response.
    
    Based on ADR-007: 4-level LOD system with distances [0, 10, 25, 50].
    """
    distances: list[float] = Field(
        default=[0, 10, 25, 50],
        description="Camera distance thresholds for LOD switching"
    )
    levels: list[LODLevel] = Field(
        default_factory=lambda: [
            LODLevel(distance=0, point_size=0.08, segments=16, use_instancing=True),
            LODLevel(distance=10, point_size=0.1, segments=None, use_instancing=False),
            LODLevel(distance=25, point_size=0.05, segments=None, use_instancing=False),
            LODLevel(distance=50, point_size=0.02, segments=None, use_instancing=False),
        ],
        description="Detail levels from highest to lowest"
    )
    max_points: int = Field(default=50000, description="Maximum points supported with LOD")
    adaptive_quality: bool = Field(default=True, description="Enable PerformanceMonitor adaptive quality")
