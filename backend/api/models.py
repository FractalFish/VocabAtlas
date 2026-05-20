from pydantic import BaseModel, ConfigDict, Field
from typing import Optional
from core.constants import (
    DEFAULT_LOD_LEVELS,
    DEFAULT_LOD_MAX_POINTS,
    DEFAULT_LOD_THRESHOLDS,
    DEFAULT_PROVIDER_NAME,
)


class EmbeddingRequest(BaseModel):
    """Request model for generating embeddings."""
    text: str = Field(..., description="Text to embed")
    model_provider: Optional[str] = Field(default="huggingface", description="Model provider: 'huggingface', 'llama-cpp', or 'mock'")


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
        default=DEFAULT_LOD_THRESHOLDS,
        description="Camera distance thresholds for LOD switching"
    )
    levels: list[LODLevel] = Field(
        default_factory=lambda: [LODLevel(**level) for level in DEFAULT_LOD_LEVELS],
        description="Detail levels from highest to lowest"
    )
    max_points: int = Field(default=DEFAULT_LOD_MAX_POINTS, description="Maximum points supported with LOD")
    adaptive_quality: bool = Field(default=True, description="Enable PerformanceMonitor adaptive quality")


# ==================== Generation Trajectory Models ====================

class TokenInfoModel(BaseModel):
    """Information about a single token in the generation trajectory.

    Field definitions follow the sampling pipeline in HuggingFaceProvider.generate():
      raw logits → temperature scaling → full softmax → entropy →
      top-p nucleus filter → top-k cap → greedy selection
    """
    id: int = Field(..., description="Token ID in vocabulary")
    text: str = Field(..., description="Token text representation")
    logit: float = Field(
        ...,
        description=(
            "Temperature-scaled logit for this token "
            "(raw_logit / temperature, applied before softmax). "
            "When temperature=1.0 this equals the raw model logit."
        ),
    )
    probability: float = Field(
        ...,
        description=(
            "Token probability from the full-vocabulary softmax computed on "
            "temperature-scaled logits. This is the *original* probability "
            "from the complete distribution — it is NOT re-normalised after "
            "top-p / top-k filtering."
        ),
    )


class TrajectoryStep(BaseModel):
    """Single step in the generation trajectory.

    Each step represents one token generation with its top-k alternatives.

    Sampling pipeline (HuggingFace provider):
      1. Raw logits from the model's last token position
      2. Temperature scaling: logits / temperature
      3. Full-vocabulary softmax → full probability distribution
      4. Shannon entropy computed on the full distribution (step 3)
      5. Top-p nucleus filter: keep the smallest set of tokens whose
         cumulative probability >= top_p (sorted descending)
      6. Top-k cap: take at most top_k tokens from the nucleus
      7. Greedy selection: the highest-probability token in the filtered
         set is always chosen (deterministic, not stochastic)
      8. All reported probabilities and logits use the values from steps
         2–3, not re-normalised post-filtering values
    """
    step: int = Field(..., description="Step index in generation (0-indexed)")
    token: TokenInfoModel = Field(..., description="The token selected at this step (greedy: highest probability in filtered set)")
    top_k_tokens: list[TokenInfoModel] = Field(
        ...,
        description=(
            "Candidate tokens at this step, ordered by probability (highest first). "
            "Contains min(top_k, nucleus_size) entries, where nucleus_size is the "
            "number of tokens required to reach the top_p cumulative probability "
            "threshold. Each token's probability and logit are from the full "
            "distribution (step 3 of the pipeline), not re-normalised."
        ),
    )
    embedding: Optional[list[float]] = Field(default=None, description="Token embedding vector if available")
    position_3d: Optional[list[float]] = Field(default=None, description="3D position in vocabulary UMAP space (stable across sessions; null if UMAP not fitted)")
    entropy: Optional[float] = Field(
        default=None,
        description=(
            "Shannon entropy H = -Σ p·log(p) computed on the *full* vocabulary "
            "distribution (before top-p/k filtering). Lower values indicate a "
            "more confident (peaked) distribution."
        ),
    )
    cluster_id: Optional[int] = Field(
        default=None,
        description="Vocabulary cluster ID assigned to this token via HDBSCAN clustering (token-based lookup). -1 = noise, null if clustering not performed.",
    )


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
    stop_sequences: Optional[list[str]] = Field(default=None, description="Custom stop sequences — generation stops when any is produced")
    repetition_window: Optional[int] = Field(default=None, ge=2, le=50, description="Stop when the last N tokens form a repeating pattern")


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
    projection_method: str = Field(
        default="umap",
        description="Dimensionality reduction method used: 'umap' or 'pca'.",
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
    used_storage: Optional[int] = None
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


# ==================== Vocabulary Cluster Models ====================

class VocabularyClusterInfo(BaseModel):
    """Single HDBSCAN cluster — geometry only, no WordNet labels."""
    id: int = Field(..., description="Cluster ID (matches HDBSCAN label)")
    size: int = Field(..., description="Number of tokens in this cluster")
    top_tokens: list[str] = Field(..., description="Up to 100 token strings from the cluster, BPE prefixes stripped")


class VocabularyClusterResponse(BaseModel):
    """Response from GET /vocabulary/cluster."""
    n_clusters: int
    noise_fraction: float
    clusters: list[VocabularyClusterInfo] = Field(..., description="Per-cluster breakdown, sorted by size descending")
    token_cluster_ids: list[int] = Field(..., description="Cluster assignment per vocabulary token. -1 = noise.")
    total_tokens: int
    min_cluster_size: int
    min_samples: int
    embedding_space: Optional[str] = None


# ==================== Vocabulary Validation Models ====================

class ClusterValidationMetrics(BaseModel):
    """Quantitative metrics from vocabulary cluster validation."""
    nmi: Optional[float] = Field(default=None, description="Normalized Mutual Information vs WordNet supersenses [0, 1]")
    ami: Optional[float] = Field(default=None, description="Adjusted Mutual Information vs WordNet supersenses [0, 1] — corrects NMI upward bias from label count")
    ari: Optional[float] = Field(default=None, description="Adjusted Rand Index vs WordNet supersenses [-1, 1]")
    silhouette: Optional[float] = Field(default=None, description="Silhouette score on 3D UMAP positions [-1, 1]")
    calinski_harabasz: Optional[float] = Field(default=None, description="Calinski-Harabasz index (higher = better separated)")
    n_clusters: int = Field(..., description="Number of clusters found by HDBSCAN")
    noise_fraction: float = Field(..., description="Fraction of tokens assigned to noise (cluster -1)")
    wn_labelled_tokens: int = Field(..., description="Tokens that received a WordNet supersense label")
    wn_evaluated_tokens: int = Field(..., description="Labelled tokens assigned to a cluster (used for NMI/ARI/AMI)")


class ClusterAnnotation(BaseModel):
    """Annotation for a single cluster from any annotation provider."""
    cluster_id: int
    dominant_supersense: Optional[str] = None
    dominant_supersense_pct: float = 0.0
    coverage: float = Field(default=0.0, description="Fraction of cluster tokens that received any label from the annotator (0-1).")
    dominant_path: Optional[list[str]] = Field(
        default=None,
        description="Hypernym path from root to dominant label (WordNet labels only). "
                    "E.g. ['entity.n.01', 'physical_entity.n.01', ..., 'artifact.n.01']"
    )


class VocabularyAnnotationResponse(BaseModel):
    """Response from GET /vocabulary/annotate — per-cluster labels, no NMI/ARI metrics."""
    annotator: str = Field(..., description="Annotator key used (e.g. 'wordnet')")
    cluster_annotations: list[ClusterAnnotation]
    wn_labelled_tokens: int = Field(..., description="Number of tokens that received a label")
    total_tokens: int


class VocabularyValidationResponse(BaseModel):
    """Response from GET /vocabulary/validate — metrics + per-cluster WordNet annotations."""
    metrics: ClusterValidationMetrics
    cluster_annotations: list[ClusterAnnotation]


# ==================== Loading Status Models ====================

class LoadingStatusResponse(BaseModel):
    """Response model for loading status endpoint.
    
    Provides detailed progress information for long-running operations
    like model loading and vocabulary UMAP fitting.
    """
    stage: str = Field(..., description="Current loading stage: idle, loading_model, extracting_embeddings, fitting_umap, ready, error")
    message: str = Field(..., description="Human-readable status message")
    progress: Optional[float] = Field(default=None, description="Progress 0.0-1.0, null if indeterminate")
    error: Optional[str] = Field(default=None, description="Error message if stage is 'error'")
    model_name: Optional[str] = Field(default=None, description="Name of model being loaded")
    vocab_size: Optional[int] = Field(default=None, description="Vocabulary size if known")


# ==================== Embedding Space Models ====================

class EmbeddingSpaceMeta(BaseModel):
    """Metadata for a supported embedding extraction space."""
    key: str = Field(..., description="Embedding space key passed as embedding_space query param")
    label: str = Field(..., description="Human-readable name")
    description: str = Field(..., description="What this space represents")
    available: bool = Field(..., description="Whether this space is supported by the requested provider")
    requires_forward_pass: bool = Field(default=False, description="Whether extraction requires model forward passes (slower)")


# ==================== Clustering Registry Models ====================

class ClusteringParameterMeta(BaseModel):
    """Metadata for a single clustering algorithm parameter."""
    key: str
    label: str
    type: str
    min: Optional[float] = None
    max: Optional[float] = None
    step: Optional[float] = None
    default: object = None
    options: Optional[list[str]] = None
    hint: Optional[str] = None


class ClusteringMethodMeta(BaseModel):
    """Metadata for a clustering algorithm."""
    key: str
    label: str
    parameters: list[ClusteringParameterMeta] = Field(default_factory=list)


# ==================== Projection Registry Models ====================

class ProjectionParameterMeta(BaseModel):
    """Metadata for a single projection method parameter."""
    key: str = Field(..., description="Parameter key passed to the provider constructor")
    label: str = Field(..., description="Human-readable parameter name")
    type: str = Field(..., description="Parameter type: int, float, choice")
    min: Optional[float] = Field(default=None, description="Minimum value (int/float types)")
    max: Optional[float] = Field(default=None, description="Maximum value (int/float types)")
    step: Optional[float] = Field(default=None, description="Step increment (int/float types)")
    default: object = Field(default=None, description="Default value")
    options: Optional[list[str]] = Field(default=None, description="Available choices (choice type)")
    hint: Optional[str] = Field(default=None, description="Human-readable explanation")


class ProjectionMethodMeta(BaseModel):
    """Metadata for a single projection method."""
    key: str = Field(..., description="Method key used in API calls")
    label: str = Field(..., description="Human-readable method name")
    parameters: list[ProjectionParameterMeta] = Field(default_factory=list, description="Configurable parameters")


# ==================== Cache Management Models ====================

class CacheDeleteResponse(BaseModel):
    """Response model for cache eviction endpoints."""
    repo_id: str = Field(..., description="Repository ID that was evicted")
    freed_bytes: int = Field(..., description="Bytes freed by the deletion")
    freed_size_str: str = Field(..., description="Human-readable freed size")
    revision_count: int = Field(..., description="Number of HF revisions deleted")
    umap_files_removed: int = Field(default=0, description="Number of UMAP/projection cache files removed")


class LoadModelRequest(BaseModel):
    """Request model for explicit model loading via POST /api/load-model."""
    provider_name: str = Field(default=DEFAULT_PROVIDER_NAME, description="Provider type: 'huggingface', 'llama-cpp', etc.")
    model_path: Optional[str] = Field(default=None, description="Model path/ID to load (e.g. 'gpt2')")
