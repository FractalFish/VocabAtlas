from pydantic import BaseModel, ConfigDict, Field
from typing import Optional


class EmbeddingRequest(BaseModel):
    """Request model for generating embeddings."""
    text: str = Field(..., description="Text to embed")
    model_provider: Optional[str] = Field(default="sentence-transformers", description="Model provider: 'sentence-transformers', 'huggingface', 'llama-cpp', or 'mock'")


class EmbeddingResponse(BaseModel):
    """Response model for embedding generation."""
    embedding: list[float]
    model: str
    provider: str
    dimensions: int
    position_3d: Optional[list[float]] = Field(default=None, description="3D position in vocabulary UMAP space, null if UMAP not loaded")


class ClusterRequest(BaseModel):
    """Request model for clustering embeddings."""
    embeddings: list[list[float]] = Field(..., description="List of embedding vectors")
    min_cluster_size: Optional[int] = Field(default=5, description="Minimum cluster size for HDBSCAN (smaller = more clusters)")
    min_samples: Optional[int] = Field(default=5, description="Minimum samples for HDBSCAN core point determination (higher = less noise)")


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


# ==================== Generation Trajectory Models ====================

class TokenInfoModel(BaseModel):
    """Information about a single token in the generation trajectory."""
    id: int = Field(..., description="Token ID in vocabulary")
    text: str = Field(..., description="Token text representation")
    logit: float = Field(..., description="Raw logit score before softmax")
    probability: float = Field(..., description="Probability after softmax")


class TrajectoryStep(BaseModel):
    """Single step in the generation trajectory.
    
    Each step represents one token generation with its top-k alternatives.
    """
    step: int = Field(..., description="Step index in generation (0-indexed)")
    token: TokenInfoModel = Field(..., description="The token selected at this step")
    top_k_tokens: list[TokenInfoModel] = Field(..., description="Top-k token alternatives at this step")
    embedding: Optional[list[float]] = Field(default=None, description="Token embedding vector if available")
    position_3d: Optional[list[float]] = Field(default=None, description="3D position after UMAP reduction")
    entropy: Optional[float] = Field(default=None, description="Shannon entropy of full probability distribution (lower = more confident)")


class GenerateRequest(BaseModel):
    """Request model for generation with trajectory streaming.
    
    Generates text token-by-token while streaming position in latent space.
    """
    prompt: str = Field(..., description="Input prompt to generate from")
    model_provider: Optional[str] = Field(default="huggingface", description="Model provider for generation")
    max_tokens: int = Field(default=50, ge=1, le=500, description="Maximum tokens to generate")
    temperature: float = Field(default=0.7, ge=0.0, le=2.0, description="Sampling temperature")
    top_k: int = Field(default=10, ge=1, le=100, description="Number of top tokens to return at each step")
    top_p: float = Field(default=0.9, gt=0.0, le=1.0, description="Nucleus sampling probability mass")


class GenerateResponse(BaseModel):
    """Non-streaming response for generation (full trajectory at once)."""
    prompt: str
    generated_text: str
    trajectory: list[TrajectoryStep]
    model: str
    provider: str


class EvaluationRequest(BaseModel):
    """Request model for clustering quality evaluation."""
    predicted_labels: list[int]
    ground_truth_labels: list[int]


class EvaluationResponse(BaseModel):
    """Response model for clustering quality metrics."""
    nmi: float  # Normalized Mutual Information [0, 1]
    ari: float  # Adjusted Rand Index [-1, 1]


# ==================== Vocabulary UMAP Models ====================

class VocabularyToken(BaseModel):
    """Single token with its 3D position in vocabulary space."""
    id: int = Field(..., description="Token ID in vocabulary")
    text: str = Field(..., description="Token text representation")
    position: list[float] = Field(..., description="3D position [x, y, z]")


class VocabularyPositionsResponse(BaseModel):
    """Response containing all vocabulary token positions.
    
    Used for rendering the vocabulary point cloud as a semantic landscape.
    Tokens at similar positions have similar embeddings.
    """
    model_name: str = Field(..., description="Model identifier")
    vocab_size: int = Field(..., description="Total vocabulary size")
    tokens: list[VocabularyToken] = Field(..., description="All tokens with 3D positions")
    is_cached: bool = Field(..., description="Whether positions were loaded from cache")
    embedding_space: str = Field(
        default="input_embeddings",
        description=(
            "Embedding space used to fit the vocabulary UMAP. "
            "'input_embeddings': token lookup table (pre-transformer, context-independent). "
            "'last_hidden_states': post-transformer single-token forward pass "
            "(richer, consistent with generate() trajectory embeddings)."
        ),
    )
    
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "model_name": "gpt2",
                "vocab_size": 50257,
                "tokens": [
                    {"id": 0, "text": "!", "position": [1.2, -0.5, 2.3]},
                    {"id": 1, "text": "\"", "position": [1.1, -0.4, 2.1]},
                ],
                "is_cached": True,
                "embedding_space": "input_embeddings",
            }
        }
    )


class ModelMetaResponse(BaseModel):
    """Lightweight model metadata returned without loading weights."""
    model_id: str
    provider: str
    vocab_size: Optional[int] = None
    architecture: Optional[str] = None
    hidden_size: Optional[int] = None
    num_parameters: Optional[int] = None
    max_position_embeddings: Optional[int] = None
    gated: bool = False
    compatible: bool = True
    compat_warnings: list[str] = Field(default_factory=list)


class VocabularyPositionsStatus(BaseModel):
    """Status of vocabulary UMAP fitting."""
    is_fitted: bool = Field(..., description="Whether vocabulary UMAP is fitted")
    model_name: Optional[str] = Field(default=None, description="Model name if fitted")
    vocab_size: Optional[int] = Field(default=None, description="Vocabulary size if fitted")
    cache_path: Optional[str] = Field(default=None, description="Cache file path")
    embedding_space: Optional[str] = Field(
        default=None,
        description=(
            "Embedding space of the fitted UMAP, or null if not fitted. "
            "'input_embeddings' or 'last_hidden_states'."
        ),
    )


# ==================== Loading Status Models ====================

class LoadingStatusResponse(BaseModel):
    """Response model for loading status endpoint.
    
    Provides detailed progress information for long-running operations
    like model loading and vocabulary UMAP fitting.
    """
    stage: str = Field(..., description="Current loading stage: idle, loading_model, extracting_embeddings, fitting_umap, ready, error")
    message: str = Field(..., description="Human-readable status message")
    progress: Optional[float] = Field(default=None, description="Progress 0.0-1.0, null if indeterminate")
    detail: Optional[str] = Field(default=None, description="Additional detail like current sub-task")
    error: Optional[str] = Field(default=None, description="Error message if stage is 'error'")
    model_name: Optional[str] = Field(default=None, description="Name of model being loaded")
    vocab_size: Optional[int] = Field(default=None, description="Vocabulary size if known")
