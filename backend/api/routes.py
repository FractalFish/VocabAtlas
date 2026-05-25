from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from api.models import (
    EmbeddingRequest, EmbeddingResponse,
    ClusterRequest, ClusterResponse,
    DimensionalityReductionRequest, DimensionalityReductionResponse,
    HealthResponse,
    LODConfig,
    GenerateRequest, GenerateResponse, TrajectoryStep, TokenInfoModel,
    EvaluationRequest, EvaluationResponse,
    VocabularyPositionsResponse, VocabularyToken, VocabularyPositionsStatus,
    VocabularyClusterInfo, VocabularyClusterResponse,
    VocabularyAnnotationResponse, VocabularyValidationResponse,
    ClusterValidationMetrics, ClusterAnnotation,
    LoadingStatusResponse,
    ModelMetaResponse,
    ProjectionMethodMeta,
    EmbeddingSpaceMeta,
    ClusteringParameterMeta, ClusteringMethodMeta,
    CacheDeleteResponse,
    LoadModelRequest,
)
from services.vocabulary_clustering import (
    VocabularyClusterState, get_cluster_state, set_cluster_state, clear_cluster_state,
)
from services.model_provider import ModelProvider, ModelInfo
from services.providers.registry import get_provider, ModelRegistry
from services.clustering import cluster_embeddings
from services.dimensionality_reduction import reduce_dimensions
from services.evaluation import evaluate_clustering
from services.projection.registry import ProjectionRegistry
from services.vocabulary_umap import get_vocabulary_umap_service, VocabularyUMAPService, evict_vocabulary_cache
from services.status_tracker import get_status_tracker, LoadingStage
from core.constants import (
    CACHE_APP_NAME,
    DEFAULT_PROVIDER_NAME,
    DEFAULT_VOCAB_MIN_CLUSTER_SIZE,
    DEFAULT_VOCAB_MIN_SAMPLES,
)
import os
import logging
import json
import asyncio
import threading
from pathlib import Path
from typing import Optional, AsyncGenerator, Callable

import numpy as np

# Work around scikit-learn 1.8.0 bug: cluster_selection_epsilon > 0 causes
# TypeError in Cython tree code. Use standalone hdbscan when epsilon is active.
try:
    import hdbscan as _hdbscan_lib
except ImportError:
    _hdbscan_lib = None


router = APIRouter()
logger = logging.getLogger(__name__)

# Global model registry with thread-safe access
_model_registry: dict[str, ModelProvider] = {}
_registry_lock = threading.Lock()

# Current vocabulary projection state (shared with cluster endpoint)
_projection_state: Optional[dict] = None

# Default model path from environment
DEFAULT_MODEL_PATH = os.environ.get("MODEL_PATH", "")
DEFAULT_PROVIDER = os.environ.get("MODEL_PROVIDER", DEFAULT_PROVIDER_NAME)

# Auto-eviction: maximum HF model cache size in GB (None = disabled)
_MAX_CACHE_SIZE_GB: Optional[float] = 20.0
_raw_limit = os.environ.get("MAX_CACHE_SIZE_GB", "")
if _raw_limit:
    try:
        _MAX_CACHE_SIZE_GB = float(_raw_limit)
        if _MAX_CACHE_SIZE_GB <= 0:
            _MAX_CACHE_SIZE_GB = None
    except ValueError:
        logger.warning("Invalid MAX_CACHE_SIZE_GB value: %s", _raw_limit)


def _short_model_name(model_id: str) -> str:
    """Extract the last segment of a model ID.
    
    e.g. 'google/gemma-4-500m-it' → 'gemma-4-500m-it'
         'community/openai/gpt2' → 'gpt2'
    """
    return model_id.rsplit("/", 1)[-1]


def create_provider(provider_name: str, model_path: str) -> ModelProvider:
    """Create a model provider instance with the specified model.
    
    Args:
        provider_name: The provider type (huggingface, sentence-transformers, etc.)
        model_path: The specific model to use (required)
        
    Returns:
        ModelProvider instance (not yet loaded)
    """
    provider = get_provider(provider_name)
    return provider


def get_model(provider_name: Optional[str] = None) -> ModelProvider:
    """Get or initialize a model provider with lazy loading.
    
    The provider is created but model is NOT loaded automatically.
    Model loading happens on-demand via load_model() calls.
    
    Thread-safe: Uses _registry_lock to protect registry access.
    """
    # Use default provider if none specified
    if provider_name is None:
        provider_name = DEFAULT_PROVIDER
    
    with _registry_lock:
        if provider_name not in _model_registry:
            # Create provider without forcing provider-specific constructor kwargs.
            provider = get_provider(provider_name)
            _model_registry[provider_name] = provider
        
        return _model_registry[provider_name]


def _ensure_provider_loaded(provider_name: str, provider: ModelProvider) -> None:
    """Load provider on-demand when a default model path is configured.

    This preserves lazy initialization while making default embedding endpoints
    usable without an explicit /api/load-model call.
    """
    if provider.is_ready():
        return

    if provider_name == DEFAULT_PROVIDER and DEFAULT_MODEL_PATH:
        provider.load_model(DEFAULT_MODEL_PATH)


def _is_model_cached(model_id: str) -> bool:
    """Check whether model weights exist in the HuggingFace cache.

    Checks the HF cache directory for blobs > 1 MB (config-only
    repos are ~1 KB, weight files are always 10+ MB).
    """
    hf_home = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
    cache_dir = Path(hf_home) / "hub" / f"models--{model_id.replace('/', '--')}" / "blobs"
    if not cache_dir.is_dir():
        return False
    try:
        for entry in cache_dir.iterdir():
            if entry.is_file() and entry.stat().st_size > 1_000_000:
                return True
    except OSError:
        pass
    return False


async def _enforce_cache_limit(exclude_model: Optional[str] = None) -> list[dict]:
    """Evict least-recently-used models until HF + UMAP cache is within MAX_CACHE_SIZE_GB.
    
    Only triggers if MAX_CACHE_SIZE_GB is configured and the total combined cache
    (HF weights + UMAP positions) exceeds the limit. Evicts repos sorted by
    last_accessed (oldest first), skipping the exclude_model if provided.
    
    Args:
        exclude_model: Repo ID to preserve (e.g., the model just downloaded)
    
    Returns:
        List of evicted repo dicts with repo_id, size_bytes, last_accessed
    """
    if _MAX_CACHE_SIZE_GB is None:
        return []
    
    try:
        from huggingface_hub import scan_cache_dir
    except ImportError:
        return []
    
    loop = asyncio.get_running_loop()
    try:
        cache_info = await loop.run_in_executor(None, scan_cache_dir)
    except Exception as e:
        logger.warning("Auto-eviction: failed to scan HF cache: %s", e)
        return []
    
    # Compute total UMAP cache size
    umap_dir = Path(
        os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local")
    ) / CACHE_APP_NAME if os.name == "nt" else Path(
        os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")
    ) / CACHE_APP_NAME
    umap_bytes = sum(
        f.stat().st_size for f in umap_dir.glob("projection_*")
        if f.is_file()
    ) if umap_dir.is_dir() else 0
    
    total_bytes = cache_info.size_on_disk + umap_bytes
    limit_bytes = int(_MAX_CACHE_SIZE_GB * 1_000_000_000)
    
    if total_bytes <= limit_bytes:
        return []
    
    logger.info(
        "Combined cache %s (HF: %s + UMAP: %s) exceeds limit %s — auto-evicting LRU models",
        _format_bytes(total_bytes), _format_bytes(cache_info.size_on_disk),
        _format_bytes(umap_bytes), _format_bytes(limit_bytes)
    )
    
    # Collect evictable repos, sorted by last_accessed (oldest first)
    evictable = []
    for repo in cache_info.repos:
        if repo.repo_id == exclude_model:
            continue
        if repo.size_on_disk < 10_000_000:  # skip config-only
            continue
        evictable.append((repo.last_accessed or 0, repo))
    evictable.sort(key=lambda x: x[0])
    
    evicted = []
    remaining = total_bytes
    for _, repo in evictable:
        if remaining <= limit_bytes:
            break
        hashes = [rev.commit_hash for rev in repo.revisions]
        if not hashes:
            continue
        try:
            strategy = cache_info.delete_revisions(*hashes)
            await loop.run_in_executor(None, strategy.execute)
            remaining -= repo.size_on_disk
            evicted.append({
                "repo_id": repo.repo_id,
                "size_bytes": repo.size_on_disk,
                "last_accessed": repo.last_accessed,
            })
            logger.info("Auto-evicted %s (%s)", repo.repo_id, strategy.expected_freed_size_str)
            
            # Also clean up UMAP cache for this model
            try:
                umap_files, umap_bytes_freed = await loop.run_in_executor(
                    None, lambda r=repo.repo_id: evict_vocabulary_cache(r)
                )
                if umap_files > 0:
                    remaining -= umap_bytes_freed
                    logger.info("  + evicted %d UMAP files (%s)", umap_files, _format_bytes(umap_bytes_freed))
            except Exception as e:
                logger.warning("  + UMAP eviction failed for %s: %s", repo.repo_id, e)
        except Exception as e:
            logger.warning("Auto-eviction: failed to evict %s: %s", repo.repo_id, e)
    
    if evicted:
        logger.info(
            "Auto-eviction complete: removed %d repos, freed %s",
            len(evicted), _format_bytes(sum(r["size_bytes"] for r in evicted))
        )
    
    return evicted


def _format_bytes(n: int) -> str:
    """Format bytes as human-readable string (e.g., '14.6 GB')."""
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} PB"


async def _load_model_with_feedback(
    display_name: str,
    load_callable: Callable[[], None],
    is_cached: bool = False,
) -> None:
    """Load a model without blocking the event loop and emit progress updates."""
    short = _short_model_name(display_name)
    status = get_status_tracker()
    status.set_loading_model(short, cached=is_cached)

    logger.info("Loading model %s (cached=%s)", display_name, is_cached)

    loop = asyncio.get_running_loop()
    load_future = loop.run_in_executor(None, load_callable)
    start_time = loop.time()

    if is_cached:
        status.set_model_progress(f"Loading {short} from cache...")
        await load_future
        logger.info("Model %s loaded in %.1fs", display_name, loop.time() - start_time)
        return

    last_logged_bucket = -1
    while True:
        done, _pending = await asyncio.wait([load_future], timeout=1.0)
        if done:
            break
        elapsed = int(loop.time() - start_time)
        status.set_model_progress(f"Downloading... ({elapsed}s)")

        logged_bucket = elapsed // 30
        if logged_bucket != last_logged_bucket:
            logger.info("Model %s still loading (%ss elapsed)", display_name, elapsed)
            last_logged_bucket = logged_bucket

    await load_future  # re-raise any exception
    logger.info("Model %s loaded in %.1fs", display_name, loop.time() - start_time)


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """Check API health status and model availability.
    
    Thread-safe: Uses _registry_lock to protect registry iteration.
    """
    # Check if any provider is loaded
    provider_status = None
    model_loaded = False
    
    with _registry_lock:
        for name, provider in _model_registry.items():
            if provider.is_ready():
                provider_status = name
                model_loaded = True
                break
    
    return HealthResponse(
        status="healthy" if model_loaded else "degraded",
        model_loaded=model_loaded,
        provider=provider_status
    )


@router.get("/model-info", response_model=ModelMetaResponse)
async def get_model_info(provider: str, model_id: str):
    """Return lightweight model metadata without loading weights.

    Fetches config.json (HuggingFace/ST) or reads GGUF header (llama.cpp) to
    surface vocab_size, storage size, architecture, and compatibility without
    downloading weights.
    Results are cached in-process (lru_cache per provider).
    """
    loop = asyncio.get_event_loop()
    meta = await loop.run_in_executor(
        None, lambda: ModelRegistry.model_meta(provider, model_id)
    )
    if meta is None:
        raise HTTPException(
            status_code=404,
            detail=f"Could not fetch metadata for '{provider}/{model_id}'"
        )
    return ModelMetaResponse(
        model_id=meta.model_id,
        provider=meta.provider,
        vocab_size=meta.vocab_size,
        architecture=meta.architecture,
        hidden_size=meta.hidden_size,
        num_parameters=meta.num_parameters,
        used_storage=meta.used_storage,
        max_position_embeddings=meta.max_position_embeddings,
        gated=meta.gated,
        compatible=meta.compatible,
        compat_warnings=meta.compat_warnings,
    )


@router.get("/models", response_model=list[dict])
async def list_models(provider: str, offset: int = 0, limit: int = 20, search: str = None):
    """List available models for a provider with pagination and search.
    
    Returns list of models with value, label, description, downloads, likes,
    and storage size when available.
    Use offset/limit to paginate through results.
    Use search to filter models by name.
    """
    models = ModelRegistry.list_models(provider, offset=offset, limit=limit, search=search)
    return [
        {"value": m.value, "label": m.label, "description": m.description,
         "downloads": m.downloads, "likes": m.likes, "used_storage": m.used_storage,
         "num_parameters": m.num_parameters}
        for m in models
    ]


@router.get("/models/cache")
async def list_cached_models():
    """List HuggingFace models currently cached on disk.

    Uses huggingface_hub.scan_cache_dir() to enumerate cached repositories
    with their sizes, revisions, and last-access timestamps.
    Runs in a threadpool to avoid blocking the event loop on filesystem I/O.
    """
    try:
        from huggingface_hub import scan_cache_dir
    except ImportError:
        return {"repos": [], "total_size_bytes": 0}

    try:
        loop = asyncio.get_running_loop()
        cache_info = await loop.run_in_executor(None, scan_cache_dir)
    except Exception as e:
        logger.error("Failed to scan model cache directory: %s", e)
        return {"repos": [], "total_size_bytes": 0}

    repos = []
    for repo in cache_info.repos:
        # Skip repos that only have config files (no weights downloaded)
        if repo.size_on_disk < 10_000_000:
            continue
        last_accessed = repo.last_accessed
        if last_accessed and not isinstance(last_accessed, str):
            from datetime import datetime
            try:
                if isinstance(last_accessed, datetime):
                    last_accessed = last_accessed.isoformat()
                elif isinstance(last_accessed, (int, float)):
                    last_accessed = datetime.fromtimestamp(float(last_accessed)).isoformat()
                else:
                    last_accessed = str(last_accessed)
            except (TypeError, ValueError, OSError):
                last_accessed = str(last_accessed)
        repos.append({
            "repo_id": repo.repo_id,
            "repo_type": repo.repo_type,
            "size_bytes": repo.size_on_disk,
            "last_accessed": last_accessed,
            "revision_count": len(repo.revisions),
        })
    return {
        "repos": sorted(repos, key=lambda r: r["size_bytes"], reverse=True),
        "total_size_bytes": cache_info.size_on_disk,
    }


@router.delete("/models/cache", response_model=CacheDeleteResponse)
async def delete_cached_model(repo_id: str):
    """Delete a model from the HuggingFace cache.
    
    Removes all cached revisions of the specified repository.
    Uses huggingface_hub.scan_cache_dir().delete_revisions() for safe deletion.
    
    Args:
        repo_id: Repository ID query param (e.g., 'google/gemma-4-500m-it')
    
    Returns:
        CacheDeleteResponse with freed size and revision count
        
    Raises:
        404: Repository not found in cache
    """
    try:
        from huggingface_hub import scan_cache_dir
    except ImportError:
        raise HTTPException(status_code=500, detail="huggingface_hub not available")
    
    try:
        loop = asyncio.get_running_loop()
        cache_info = await loop.run_in_executor(None, scan_cache_dir)
    except Exception as e:
        logger.error("Failed to scan model cache directory: %s", e)
        raise HTTPException(status_code=500, detail=f"Failed to scan cache: {str(e)}")
    
    # Find the matching repo
    target_repo = None
    for repo in cache_info.repos:
        if repo.repo_id == repo_id:
            target_repo = repo
            break
    
    if target_repo is None:
        raise HTTPException(
            status_code=404,
            detail=f"Repository '{repo_id}' not found in cache"
        )
    
    # Collect all revision commit hashes for this repo
    hashes = [rev.commit_hash for rev in target_repo.revisions]
    if not hashes:
        raise HTTPException(
            status_code=404,
            detail=f"Repository '{repo_id}' found but has no cached revisions"
        )
    
    # Create and execute the deletion strategy
    try:
        strategy = cache_info.delete_revisions(*hashes)
        logger.info(
            "Evicting %s from HF cache: %d revisions, %s",
            repo_id, len(hashes), strategy.expected_freed_size_str
        )
        await loop.run_in_executor(None, strategy.execute)
    except Exception as e:
        logger.exception("Failed to evict %s from HF cache", repo_id)
        raise HTTPException(status_code=500, detail=f"Failed to evict cache: {str(e)}")
    
    # Also evict any UMAP cache files for this model
    umap_files, umap_bytes = await loop.run_in_executor(
        None, lambda: evict_vocabulary_cache(repo_id)
    )
    if umap_files > 0:
        logger.info("Evicted %d UMAP cache files for %s (%d bytes)", umap_files, repo_id, umap_bytes)
    
    total_freed = strategy.expected_freed_size + umap_bytes
    total_str = strategy.expected_freed_size_str
    if umap_bytes > 0:
        total_str = f"{strategy.expected_freed_size_str} + {umap_bytes / 1_000_000:.1f}MB UMAP"
    
    return CacheDeleteResponse(
        repo_id=repo_id,
        freed_bytes=total_freed,
        freed_size_str=total_str,
        revision_count=len(hashes),
        umap_files_removed=umap_files,
    )


@router.get("/providers", response_model=list[str])
async def list_providers():
    """List available provider types (excluding internal/testing providers)."""
    return [p for p in ModelRegistry.list_providers() if p != "mock"]


@router.get("/providers/info", response_model=list[dict])
async def list_providers_with_info():
    """List available providers with labels (excluding internal/testing providers)."""
    providers = ModelRegistry.list_providers_with_info()
    return [{"value": p.value, "label": p.label} for p in providers if p.value != "mock"]


@router.get("/projections", response_model=list[ProjectionMethodMeta])
async def list_projections():
    """List available projection methods with parameter schemas.

    Returns projection methods (UMAP, PCA) with their configurable parameters,
    including type, min/max/step ranges, and defaults. The frontend uses this
    to dynamically render projection configuration controls.
    """
    meta = ProjectionRegistry.list_projections_meta()
    return [ProjectionMethodMeta(**m) for m in meta]


_EMBEDDING_SPACE_META = {
    "input_embeddings": {
        "label": "Input Embeddings",
        "description": (
            "The model's token lookup table — each token's learned vector from pre-training. "
            "Fast: reads the embedding matrix directly without any forward pass."
        ),
        "requires_forward_pass": False,
    },
    "last_hidden_states": {
        "label": "Last Hidden States",
        "description": (
            "Representations from the final transformer layer after attention and feed-forward passes. "
            "Captures richer, attention-enriched semantics but requires a batched forward pass "
            "over all vocabulary tokens (slower, ~minutes for large vocabularies)."
        ),
        "requires_forward_pass": True,
    },
}

_HDBSCAN_PARAMETER_SCHEMA = [
    {
        "key": "min_cluster_size",
        "label": "Min Cluster Size",
        "type": "int",
        "min": 2,
        "max": 500,
        "step": 1,
        "default": DEFAULT_VOCAB_MIN_CLUSTER_SIZE,
        "hint": "Smallest group of tokens that qualifies as a cluster. Larger values → fewer, bigger clusters.",
    },
    {
        "key": "min_samples",
        "label": "Min Samples",
        "type": "int",
        "min": 1,
        "max": 100,
        "step": 1,
        "default": DEFAULT_VOCAB_MIN_SAMPLES,
        "hint": "Controls noise sensitivity. Higher values label more border tokens as noise (−1).",
    },
    {
        "key": "cluster_selection_epsilon",
        "label": "Selection Epsilon",
        "type": "float",
        "min": 0.0,
        "max": 1.0,
        "step": 0.05,
        "default": 0.0,
        "hint": "Maximum cluster spread before merging. Higher values merge nearby clusters and reduce noise. Start at 0.0 and increase if noise is too high.",
    },
    {
        "key": "cluster_selection_method",
        "label": "Selection Method",
        "type": "choice",
        "options": ["eom", "leaf"],
        "default": "eom",
        "hint": "'eom' (Excess of Mass) finds variable-size clusters. 'leaf' finds compact, similar-size clusters.",
    },
]


@router.get("/embedding-spaces", response_model=list[EmbeddingSpaceMeta])
async def list_embedding_spaces(provider_name: Optional[str] = None):
    """List available embedding extraction spaces for the given provider.

    Returns all known embedding spaces and whether each is supported by the
    requested provider. The frontend uses this to dynamically populate the
    embedding space selector in the pipeline wizard.
    """
    prov_name = (provider_name or DEFAULT_PROVIDER).lower()
    if not ModelRegistry.has_provider(prov_name):
        raise HTTPException(status_code=404, detail=f"Unknown provider: {prov_name!r}")
    provider_cls = ModelRegistry.get_provider_class(prov_name)
    supported = getattr(provider_cls, "SUPPORTED_EMBEDDING_SPACES", ["input_embeddings"])
    return [
        EmbeddingSpaceMeta(key=key, available=key in supported, **meta)
        for key, meta in _EMBEDDING_SPACE_META.items()
    ]


@router.get("/clustering-methods", response_model=list[ClusteringMethodMeta])
async def list_clustering_methods():
    """List available clustering algorithms with configurable parameter schemas.

    Returns algorithm metadata and parameter schemas (type, min/max/step, default, hint)
    so the frontend can dynamically render clustering configuration controls.
    """
    return [
        ClusteringMethodMeta(
            key="hdbscan",
            label="HDBSCAN",
            parameters=[ClusteringParameterMeta(**p) for p in _HDBSCAN_PARAMETER_SCHEMA],
        )
    ]


@router.get("/status", response_model=LoadingStatusResponse)
async def get_loading_status():
    """Get detailed loading status for long-running operations.
    
    Returns current stage, progress, and human-readable messages.
    Poll this endpoint to show loading progress in the UI.
    
    Stages:
    - idle: Nothing happening
    - loading_model: Model weights being loaded
    - extracting_embeddings: Getting vocabulary embeddings
    - fitting_umap: Computing UMAP positions (can take minutes)
    - ready: All operations complete
    - error: An error occurred
    """
    status = get_status_tracker()
    state = status.get_state()
    
    return LoadingStatusResponse(
        stage=state.stage.value,
        message=state.message,
        progress=state.progress,
        error=state.error,
        model_name=state.model_name,
        vocab_size=state.vocab_size,
    )


async def status_stream_generator() -> AsyncGenerator[str, None]:
    """Stream status updates as Server-Sent Events.
    
    Yields current status whenever it changes.
    Frontend connects via EventSource to /api/status/stream.
    """
    status = get_status_tracker()
    last_state: Optional[str] = None
    
    while True:
        state = status.get_state()
        current_state = f"{state.stage.value}:{state.message}:{state.progress}:{state.error}:{state.model_name}:{state.vocab_size}"
        
        # Only send if state changed
        if current_state != last_state:
            last_state = current_state
            
            status_data = {
                "stage": state.stage.value,
                "message": state.message,
                "progress": state.progress,
                "error": state.error,
                "model_name": state.model_name,
                "vocab_size": state.vocab_size,
            }
            yield f"data: {json.dumps(status_data)}\n\n"
        
        await asyncio.sleep(0.5)


@router.get("/status/stream")
async def stream_loading_status():
    """Stream status updates via Server-Sent Events.
    
    Use EventSource in frontend to receive real-time status updates.
    This replaces polling /api/status.
    """
    return StreamingResponse(
        status_stream_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        }
    )


async def _get_projection_positions(embeddings: list[list[float]]) -> list[list[float] | None]:
    """Try to project embeddings into fitted vocabulary projection space.

    Returns None per item if no projection is fitted or transform fails.
    """
    if _projection_state is None or _projection_state.get("provider") is None:
        return [None] * len(embeddings)
    try:
        loop = asyncio.get_event_loop()
        provider = _projection_state["provider"]
        embeddings_array = np.array(embeddings)
        positions = await loop.run_in_executor(None, lambda: provider.transform(embeddings_array))
        return [p.tolist() for p in positions]
    except Exception as e:
        logger.warning("Projection transform failed for embeddings: %s", e)
        return [None] * len(embeddings)


@router.post("/embed", response_model=EmbeddingResponse)
async def generate_embedding(request: EmbeddingRequest):
    """Generate embedding for input text and project to vocabulary UMAP space if available."""
    try:
        provider_name = request.model_provider or DEFAULT_PROVIDER
        provider = get_model(provider_name)
        _ensure_provider_loaded(provider_name, provider)
        embedding = provider.embed(request.text)
        positions = await _get_projection_positions([embedding])
        return EmbeddingResponse(
            embedding=embedding,
            model=provider.model_name,
            provider=request.model_provider or DEFAULT_PROVIDER,
            dimensions=len(embedding),
            position_3d=positions[0],
        )
    except ValueError as e:
        logger.exception("Embedding generation failed due to invalid input")
        raise HTTPException(status_code=500, detail=f"Embedding generation failed: {str(e)}")
    except RuntimeError as e:
        logger.exception("Embedding generation failed because the model is unavailable")
        raise HTTPException(status_code=500, detail=f"Embedding generation failed: {str(e)}")
    except Exception as e:
        logger.exception("Embedding generation failed")
        raise HTTPException(status_code=500, detail=f"Embedding generation failed: {str(e)}")


@router.post("/embed/batch", response_model=list[EmbeddingResponse])
async def generate_embeddings_batch(requests: list[EmbeddingRequest]):
    """Generate embeddings for multiple texts and project to vocabulary UMAP space if available."""
    raw_embeddings = []
    meta = []

    for req in requests:
        try:
            provider_name = req.model_provider or DEFAULT_PROVIDER
            provider = get_model(provider_name)
            _ensure_provider_loaded(provider_name, provider)
            embedding = provider.embed(req.text)
            raw_embeddings.append(embedding)
            meta.append((provider.model_name, provider_name, len(embedding)))
        except ValueError as e:
            logger.exception("Batch embedding failed due to invalid input")
            raise HTTPException(status_code=500, detail=f"Batch embedding failed for text: {req.text[:50]}... Error: {str(e)}")
        except RuntimeError as e:
            logger.exception("Batch embedding failed because the model is unavailable")
            raise HTTPException(status_code=500, detail=f"Batch embedding failed for text: {req.text[:50]}... Error: {str(e)}")
        except Exception as e:
            logger.exception("Batch embedding failed")
            raise HTTPException(status_code=500, detail=f"Batch embedding failed for text: {req.text[:50]}... Error: {str(e)}")

    positions = await _get_projection_positions(raw_embeddings)
    return [
        EmbeddingResponse(
            embedding=emb,
            model=model_name,
            provider=provider_name,
            dimensions=dims,
            position_3d=positions[i],
        )
        for i, (emb, (model_name, provider_name, dims)) in enumerate(zip(raw_embeddings, meta))
    ]


@router.post("/cluster", response_model=ClusterResponse)
async def cluster_embeddings_endpoint(request: ClusterRequest):
    """Cluster embeddings using HDBSCAN."""
    try:
        labels, probabilities = cluster_embeddings(
            embeddings=request.embeddings,
            min_cluster_size=request.min_cluster_size or 5,
            min_samples=request.min_samples or 5
        )
        
        num_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        num_noise = sum(1 for label in labels if label == -1)
        
        return ClusterResponse(
            labels=labels,
            probabilities=probabilities.tolist() if probabilities is not None else None,
            num_clusters=num_clusters,
            num_noise=num_noise
        )
    except ValueError as e:
        logger.exception("Clustering failed due to invalid input")
        raise HTTPException(status_code=500, detail=f"Clustering failed: {str(e)}")
    except RuntimeError as e:
        logger.exception("Clustering failed because the model is unavailable")
        raise HTTPException(status_code=500, detail=f"Clustering failed: {str(e)}")
    except Exception as e:
        logger.exception("Clustering failed")
        raise HTTPException(status_code=500, detail=f"Clustering failed: {str(e)}")


@router.post("/reduce", response_model=DimensionalityReductionResponse)
async def reduce_dimensions_endpoint(request: DimensionalityReductionRequest):
    """Reduce embedding dimensions using UMAP."""
    try:
        coordinates = reduce_dimensions(
            embeddings=request.embeddings,
            n_components=request.n_components or 2,
            n_neighbors=request.n_neighbors or 15,
            min_dist=request.min_dist or 0.1
        )
        
        original_dim = len(request.embeddings[0]) if request.embeddings else 0
        
        return DimensionalityReductionResponse(
            coordinates=coordinates,
            n_components=request.n_components,
            original_dimensions=original_dim,
            reduced_dimensions=request.n_components
        )
    except ValueError as e:
        logger.exception("Dimensionality reduction failed due to invalid input")
        raise HTTPException(status_code=500, detail=f"Dimensionality reduction failed: {str(e)}")
    except RuntimeError as e:
        logger.exception("Dimensionality reduction failed because the model is unavailable")
        raise HTTPException(status_code=500, detail=f"Dimensionality reduction failed: {str(e)}")
    except Exception as e:
        logger.exception("Dimensionality reduction failed")
        raise HTTPException(status_code=500, detail=f"Dimensionality reduction failed: {str(e)}")


@router.post("/load-model")
async def load_model(request: LoadModelRequest):
    """Explicitly load a model provider.
    
    Accepts a JSON body with:
        provider_name: The provider type (default: huggingface)
        model_path: The model to load (required - use /api/models to find available models)
    """
    try:
        provider_name = request.provider_name
        model_path = request.model_path

        if provider_name != "mock" and not model_path:
            raise HTTPException(
                status_code=400,
                detail="model_path is required. Use /api/models to browse available models."
            )
        
        # Create a fresh provider — do not mutate the one in the registry
        # so concurrent embedding/generation requests are not affected
        provider = get_provider(provider_name)

        if provider_name != "mock":
            is_cached = _is_model_cached(model_path)
            model_size_bytes = None
            await _load_model_with_feedback(
                model_path,
                lambda: provider.load_model(model_path),
                is_cached=is_cached,
            )
            if not is_cached:
                await _enforce_cache_limit(exclude_model=model_path)
        else:
            await _load_model_with_feedback("mock", provider.load_model, is_cached=True)
        with _registry_lock:
            old = _model_registry.get(provider_name)
            _model_registry[provider_name] = provider
        # Unload the old provider AFTER swapping — no new requests will find it.
        # In-flight requests already hold their reference; they complete independently.
        if old is not None:
            old.unload()
        get_status_tracker().set_ready()
        
        return {"status": "loaded", "provider": provider_name, "model": provider.model_name}
    except ValueError as e:
        logger.exception("Failed to load model due to invalid input")
        get_status_tracker().set_error(str(e))
        raise HTTPException(status_code=500, detail=f"Failed to load model: {str(e)}")
    except RuntimeError as e:
        logger.exception("Failed to load model because the provider is unavailable")
        get_status_tracker().set_error(str(e))
        raise HTTPException(status_code=500, detail=f"Failed to load model: {str(e)}")
    except Exception as e:
        logger.exception("Failed to load model")
        get_status_tracker().set_error(str(e))
        raise HTTPException(status_code=500, detail=f"Failed to load model: {str(e)}")


# ==================== LOD Configuration ====================

@router.get("/lod/config", response_model=LODConfig)
async def get_lod_config():
    """Get Level-of-Detail configuration for 3D visualization.
    
    Returns default LOD thresholds based on ADR-007:
    - Level 0 (0-10): High detail with instanced spheres
    - Level 1 (10-25): Medium detail points
    - Level 2 (25-50): Low detail points  
    - Level 3 (50+): Minimal detail for distant viewing
    
    These values can be overridden by frontend for experimentation.
    """
    return LODConfig()


# ==================== Vocabulary UMAP (ADR-008) ====================

@router.get("/vocabulary/status", response_model=VocabularyPositionsStatus)
async def get_vocabulary_status(model_name: Optional[str] = None):
    """Check if vocabulary UMAP/projection is fitted and cached.
    
    Returns the current status of vocabulary projection fitting.
    Use this to determine if /vocabulary/positions will return cached data
    or require fitting (which can take several minutes for large vocabularies).
    
    Args:
        model_name: Optional model name to check projection cache for
    """
    if _projection_state is not None:
        provider = _projection_state["provider"]
        return VocabularyPositionsStatus(
            is_fitted=True,
            model_name=_projection_state["model_name"],
            vocab_size=len(_projection_state["token_ids"]),
            cache_path=str(getattr(provider, "cache_dir", "")),
        )

    # Not in memory — scan projection cache files for the requested model
    import re as _re
    if model_name:
        model_prefix = _re.sub(r'[<>:"/\\|?*]', '-', model_name)
        if os.name == "nt":
            cache_dir = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local")) / CACHE_APP_NAME
        else:
            cache_dir = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / CACHE_APP_NAME
        for npz_path in cache_dir.glob("projection_positions_*.npz"):
            if model_prefix in npz_path.name:
                return VocabularyPositionsStatus(
                    is_fitted=True,
                    model_name=model_name,
                    vocab_size=None,
                    cache_path=str(npz_path),
                )

    return VocabularyPositionsStatus(
        is_fitted=False,
        model_name=None,
        vocab_size=None,
        cache_path=None,
    )


@router.get("/vocabulary/positions", response_model=VocabularyPositionsResponse)
async def get_vocabulary_positions(
    provider_name: Optional[str] = None,
    model_name: Optional[str] = None,
    force_refit: bool = False,
    projection: Optional[str] = None,
    projection_params: Optional[str] = None,
    embedding_space: str = "input_embeddings",
):
    """Get 3D positions for all vocabulary tokens.

    Returns pre-computed positions for the full vocabulary using the requested
    projection method. If not cached, will fit on demand (can take 1-5 minutes).

    The vocabulary positions create a consistent coordinate space where:
    - Similar tokens cluster together
    - Positions are stable across generations
    - Trajectory tokens map to their vocabulary positions

    Args:
        provider_name: Model provider to use
        model_name: Specific model to load (required)
        force_refit: Force re-fitting even if cached
        projection: Dimensionality reduction method — available methods from
            ProjectionRegistry.list_projections() (default: first available)
        projection_params: JSON-encoded dict of provider-specific parameters
            (e.g. '{"n_neighbors": 30, "min_dist": 0.2}' for UMAP). Only params
            accepted by the chosen provider's constructor are applied.

    Returns:
        VocabularyPositionsResponse with all token positions
    """
    global _projection_state
    try:
        # Parse generic projection params
        parsed_params: dict = {}
        if projection_params:
            try:
                parsed_params = json.loads(projection_params)
                if not isinstance(parsed_params, dict):
                    raise HTTPException(
                        status_code=400,
                        detail="projection_params must be a JSON object (dict)."
                    )
            except json.JSONDecodeError as exc:
                raise HTTPException(
                    status_code=400,
                    detail=f"Invalid JSON in projection_params: {exc}"
                )

        # Get the model provider
        prov_name = provider_name or DEFAULT_PROVIDER

        # Initialize status tracker
        status = get_status_tracker()

        # Create provider with specific model if provided
        provider = get_model(prov_name)

        # Load the specific model - must be provided
        if not model_name:
            raise HTTPException(
                status_code=400,
                detail="model_name is required. Use /api/models to browse available models."
            )

        is_cached = _is_model_cached(model_name)
        await _load_model_with_feedback(model_name, lambda: provider.load_model(model_name), is_cached=is_cached)
        if not is_cached:
            await _enforce_cache_limit(exclude_model=model_name)
        # Use model_name for cache key
        cache_model_name = model_name
        vocab_size = provider.vocab_size

        # Validate and resolve projection method
        available_projections = ProjectionRegistry.list_projections()
        if projection is None:
            projection = available_projections[0]
        projection = projection.lower()
        if projection not in available_projections:
            raise HTTPException(
                status_code=400,
                detail=f"Unknown projection method: '{projection}'. "
                       f"Available: {', '.join(available_projections)}"
            )

        # Create projection provider via registry with generic params
        # Each provider validates its own kwargs in __init__
        projection_provider = ProjectionRegistry.create(projection, **parsed_params)

        # Validate embedding_space
        supported_spaces = getattr(provider.__class__, "SUPPORTED_EMBEDDING_SPACES", ["input_embeddings"])
        if embedding_space not in supported_spaces:
            raise HTTPException(
                status_code=400,
                detail=f"Embedding space '{embedding_space}' is not supported by provider '{prov_name}'. "
                       f"Supported: {', '.join(supported_spaces)}"
            )

        # Build cache key from actual provider configuration (include embedding_space)
        cache_key_parts = [cache_model_name, str(vocab_size), embedding_space, projection]
        for k, v in sorted(parsed_params.items()):
            cache_key_parts.append(f"{k}={v}")
        cache_key = ":".join(cache_key_parts)

        # Try to load projection from cache first — if hit, skip expensive extraction
        is_cached = False
        if not force_refit and projection_provider.load(cache_key):
            is_cached = True
            status.set_ready()
        
        if not is_cached:
            # Extract embeddings (needed for projection fitting)
            status.set_extracting_embeddings(vocab_size)
            loop = asyncio.get_running_loop()

            if embedding_space == "last_hidden_states" and hasattr(provider, "get_vocab_last_hidden_states_numpy"):
                vocab_embeddings = await loop.run_in_executor(
                    None,
                    lambda: provider.get_vocab_last_hidden_states_numpy(
                        progress_callback=lambda p, t: status.set_extraction_progress(p, t)
                    )
                )
            elif hasattr(provider, 'get_vocab_embeddings_numpy'):
                vocab_embeddings = await loop.run_in_executor(
                    None,
                    lambda: provider.get_vocab_embeddings_numpy(
                        progress_callback=lambda p, t: status.set_extraction_progress(p, t)
                    )
                )
            else:
                vocab_embeddings = await loop.run_in_executor(
                    None,
                    lambda: provider.get_vocab_embeddings(
                        progress_callback=lambda p, t: status.set_extraction_progress(p, t)
                    )
                )

            token_texts, token_ids, embeddings_array = vocab_embeddings

            # Fit projection
            logger.info(
                "Fitting vocabulary projection (%s) for %s (%d tokens)...",
                projection, cache_model_name, vocab_size
            )
            status.set_fitting_umap(vocab_size)
            await loop.run_in_executor(
                None,
                lambda: projection_provider.fit(embeddings_array, cache_key,
                    progress_callback=lambda e, t, phase="epoch": status.set_umap_progress(e, t, phase),
                    token_ids=np.array(token_ids, dtype=np.int64))
            )
            is_cached = False
            # Cluster labels from a previous projection are no longer valid
            clear_cluster_state()
            status.set_ready()
        else:
            # Projection is cached — use stored token IDs or fetch from tokenizer
            loop = asyncio.get_running_loop()
            stored_ids = projection_provider.get_token_ids()
            if stored_ids is not None and len(stored_ids) > 0:
                token_ids = stored_ids.tolist()
                token_texts = await loop.run_in_executor(
                    None,
                    lambda: [provider.get_tokenizer().decode([int(tid)]) for tid in token_ids]
                )
            else:
                # Legacy cache without stored token IDs — fetch from tokenizer
                def _get_token_info():
                    tok = provider.get_tokenizer()
                    vocab = tok.get_vocab() if hasattr(tok, "get_vocab") else tok
                    # Match the ordering used when embeddings were originally extracted:
                    # input_embeddings: dict insertion order (get_vocab_embeddings_numpy)
                    # last_hidden_states: sorted by token ID (get_vocab_last_hidden_states_numpy)
                    if embedding_space == "last_hidden_states":
                        if isinstance(next(iter(vocab.keys())), str):
                            items = sorted(vocab.items(), key=lambda x: x[1])  # HF: (str, int)
                        else:
                            items = sorted(vocab.items(), key=lambda x: x[0])  # mock: (int, str)
                    else:
                        items = vocab.items()
                    token_texts = []
                    token_ids = []
                    for k, v in items:
                        if isinstance(k, str):
                            token_texts.append(k)
                            token_ids.append(v)
                        else:
                            token_texts.append(v)
                            token_ids.append(k)
                    return token_texts, token_ids
                loop = asyncio.get_running_loop()
                token_texts, token_ids = await loop.run_in_executor(None, _get_token_info)

        positions = projection_provider.get_positions()
        if positions is None:
            raise HTTPException(status_code=500, detail="Projection failed to produce positions")

        # Store projection state for cluster/annotation endpoints (projection-agnostic)
        _projection_state = {
            "positions": positions,
            "token_texts": token_texts,
            "token_ids": token_ids,
            "token_id_to_index": {int(token_ids[i]): i for i in range(len(token_ids))},
            "model_name": cache_model_name,
            "embedding_space": embedding_space,
            "projection_method": projection,
            "cache_key": cache_key,
            "provider": projection_provider,
        }

        # Build response
        tokens = [
            VocabularyToken(
                id=token_ids[i],
                text=token_texts[i],
                position=positions[i].tolist(),
            )
            for i in range(len(token_ids))
        ]

        return VocabularyPositionsResponse(
            model_name=cache_model_name,
            vocab_size=len(tokens),
            tokens=tokens,
            is_cached=is_cached,
            embedding_space=embedding_space,
            projection_method=projection,
        )

    except RuntimeError as e:
        logger.exception("Failed to get vocabulary positions")
        get_status_tracker().set_error(str(e))
        raise HTTPException(status_code=503, detail=f"Model not available: {str(e)}")
    except Exception as e:
        logger.exception("Failed to get vocabulary positions")
        get_status_tracker().set_error(str(e))
        raise HTTPException(status_code=500, detail=f"Failed to get vocabulary positions: {str(e)}")


# ==================== Vocabulary Cluster + Validation ====================


@router.get("/vocabulary/cluster", response_model=VocabularyClusterResponse)
async def cluster_vocabulary(
    min_cluster_size: int = DEFAULT_VOCAB_MIN_CLUSTER_SIZE,
    min_samples: int = DEFAULT_VOCAB_MIN_SAMPLES,
    cluster_selection_epsilon: float = 0.0,
    cluster_selection_method: str = "eom",
):
    """Run HDBSCAN on the current vocabulary UMAP positions.

    Requires the vocabulary UMAP to be fitted (via GET /vocabulary/positions).
    Stores cluster labels server-side so that GET /vocabulary/validate can read
    them without re-running HDBSCAN.

    Args:
        min_cluster_size: Smallest retained cluster; larger values merge small
            clusters into noise (default 30).
        min_samples: Density threshold; higher values label more points as
            noise (default 5).
    """
    from sklearn.cluster import HDBSCAN
    import numpy as np

    if _projection_state is None:
        raise HTTPException(
            status_code=400,
            detail="Vocabulary projection not fitted. Call GET /vocabulary/positions first."
        )

    token_texts: list[str] = _projection_state["token_texts"]
    positions: np.ndarray = _projection_state["positions"]
    n_tokens = len(token_texts)

    if min_cluster_size < 2:
        raise HTTPException(status_code=400, detail="min_cluster_size must be >= 2")
    if min_samples < 1:
        raise HTTPException(status_code=400, detail="min_samples must be >= 1")
    if min_cluster_size > n_tokens:
        raise HTTPException(
            status_code=400,
            detail=f"min_cluster_size ({min_cluster_size}) exceeds vocabulary size ({n_tokens})"
        )

    if cluster_selection_method not in ("eom", "leaf"):
        raise HTTPException(status_code=400, detail="cluster_selection_method must be 'eom' or 'leaf'")

    loop = asyncio.get_event_loop()

    # sklearn 1.8.0 Cython bug: cluster_selection_epsilon > 0 triggers
    # TypeError in traverse_upwards. Use standalone hdbscan when needed.
    if cluster_selection_epsilon > 0.0 and _hdbscan_lib is not None:
        hdb = _hdbscan_lib.HDBSCAN(
            min_cluster_size=min_cluster_size,
            min_samples=min_samples,
            cluster_selection_epsilon=float(cluster_selection_epsilon),
            cluster_selection_method=cluster_selection_method,
            allow_single_cluster=True,
            metric='euclidean',
        )
    else:
        if cluster_selection_epsilon > 0.0:
            logger.warning(
                "cluster_selection_epsilon=%s ignored: install 'hdbscan' package to use epsilon > 0 with scikit-learn 1.8.0",
                cluster_selection_epsilon,
            )
        hdb = HDBSCAN(
            min_cluster_size=min_cluster_size,
            min_samples=min_samples,
            cluster_selection_method=cluster_selection_method,
            allow_single_cluster=True,
        )
    try:
        cluster_labels: np.ndarray = await loop.run_in_executor(None, lambda: hdb.fit_predict(positions))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=f"HDBSCAN failed: {e}")
    except Exception as e:
        logger.exception("HDBSCAN failed unexpectedly")
        raise HTTPException(status_code=500, detail=f"HDBSCAN failed: {e}")

    labels_list: list[int] = cluster_labels.tolist()
    unique_clusters = sorted(c for c in set(labels_list) if c != -1)
    n_clusters = len(unique_clusters)
    noise_fraction = float((cluster_labels == -1).mean())

    cluster_to_indices: dict[int, list[int]] = {cid: [] for cid in unique_clusters}
    for i, lbl in enumerate(labels_list):
        if lbl != -1:
            cluster_to_indices[lbl].append(i)

    clusters_out: list[VocabularyClusterInfo] = []
    for cid in unique_clusters:
        member_indices = cluster_to_indices[cid]
        top_tokens = [
            token_texts[i].lstrip("Ġ▁").lstrip("##") or token_texts[i]
            for i in member_indices[:100]
        ]
        clusters_out.append(VocabularyClusterInfo(
            id=cid, size=len(member_indices), top_tokens=top_tokens,
        ))
    clusters_out.sort(key=lambda c: c.size, reverse=True)

    # Store labels server-side for the subsequent validate call.
    # token_id_to_cluster is the canonical lookup used by generate_trajectory_stream —
    # built once here from the same index as the projection, eliminating the off-by-index
    # bug that arose from treating token_id as a raw array index.
    embedding_space = _projection_state.get("embedding_space") if _projection_state else None
    token_ids_list: list = _projection_state["token_ids"]
    token_id_to_cluster: dict = {
        int(token_ids_list[i]): int(cluster_labels[i])
        for i in range(len(cluster_labels))
    }
    set_cluster_state(VocabularyClusterState(
        labels=cluster_labels,
        model_hash=_projection_state["cache_key"] if _projection_state else "",
        n_clusters=n_clusters,
        noise_fraction=noise_fraction,
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        embedding_space=embedding_space,
        token_id_to_cluster=token_id_to_cluster,
    ))

    return VocabularyClusterResponse(
        n_clusters=n_clusters,
        noise_fraction=noise_fraction,
        clusters=clusters_out,
        token_cluster_ids=cluster_labels.tolist(),
        total_tokens=len(token_texts),
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        embedding_space=embedding_space,
    )


def _get_cluster_annotations(
    cluster_labels,
    token_texts: list[str],
    annotator: str,
    progress_callback: Optional[Callable[[float, str], None]] = None,
    annotator_kwargs: Optional[dict] = None,
) -> tuple[list[ClusterAnnotation], list[int], list[str]]:
    """Run an annotation provider and build per-cluster annotations.

    Returns (annotations, valid_indices, labels) so callers that need
    per-token alignment (e.g. for NMI/ARI) can reuse the raw label data
    without running the provider a second time.
    """
    from services.annotation_providers.registry import AnnotationRegistry
    from collections import Counter

    provider = AnnotationRegistry.create(annotator, **(annotator_kwargs or {}))
    valid_indices, labels = provider.annotate(token_texts)

    if progress_callback:
        progress_callback(0.5, "Annotation complete, building cluster summaries...")

    label_by_idx: dict[int, str] = {valid_indices[i]: labels[i] for i in range(len(valid_indices))}
    labels_list = cluster_labels.tolist()
    unique_clusters = sorted(c for c in set(labels_list) if c != -1)
    cluster_to_indices: dict[int, list[int]] = {cid: [] for cid in unique_clusters}
    for i, lbl in enumerate(labels_list):
        if lbl != -1:
            cluster_to_indices[lbl].append(i)
    # Per-cluster depth optimisation when the provider exposes full hypernym paths.
    # For each cluster we search from min_depth to max_depth and pick the deepest
    # depth that has any agreement. Coverage is shown in the UI separately so the
    # user can judge quality without a configurable purity floor.
    use_path_optimisation = hasattr(provider, 'annotate_paths')
    path_by_idx: dict[int, list[str]] = {}        # token index → full hypernym path
    structural_by_idx: dict[int, str] = {}        # token index → structural label

    if use_path_optimisation:
        path_valid_indices, all_paths, all_structural = provider.annotate_paths(token_texts)
        for ii, path, struct in zip(path_valid_indices, all_paths, all_structural):
            if struct is not None:
                structural_by_idx[ii] = struct
            else:
                path_by_idx[ii] = path
        # Rebuild label_by_idx from fixed-depth cut so callers that need raw labels
        # (e.g. NMI/ARI) still get a consistent flat list.
        max_depth = getattr(provider, '_max_depth', 7)
        for ii, path in path_by_idx.items():
            label_by_idx[ii] = path[min(max_depth, len(path) - 1)] if path else "entity.n.01"
        for ii, lbl in structural_by_idx.items():
            label_by_idx[ii] = lbl

    max_depth = getattr(provider, '_max_depth', 7)

    annotations: list[ClusterAnnotation] = []
    for idx, cid in enumerate(unique_clusters):
        member_indices = cluster_to_indices[cid]
        dominant = None
        dominant_pct = 0.0
        dominant_path = None

        if use_path_optimisation:
            # Collect paths and structural labels for this cluster's members
            member_paths = [path_by_idx[i] for i in member_indices if i in path_by_idx]
            member_structural = [structural_by_idx[i] for i in member_indices if i in structural_by_idx]

            cluster_total = len(member_indices)

            if member_paths:
                # Full scan over [min_depth, max_depth] — maximize depth × purity.
                # Only hypernym paths participate; structural labels are excluded so
                # a handful of "numeric" tokens can't override a semantic majority.
                min_depth_val = getattr(provider, '_min_depth', 3)
                best_score = -1.0
                best_label = None
                best_pct = 0.0
                best_depth_seen = -1

                for depth in range(min_depth_val, max_depth + 1):
                    depth_labels = [p[min(depth, len(p) - 1)] for p in member_paths]
                    if not depth_labels:
                        continue
                    most_common, count = Counter(depth_labels).most_common(1)[0]
                    purity = count / len(depth_labels)
                    score = depth * purity
                    if score > best_score:
                        best_score = score
                        best_depth_seen = depth
                        best_label = most_common
                        best_pct = purity

                dominant = best_label
                # Display percentage against the full cluster so 100% means the whole cluster agrees
                chosen_depth = best_depth_seen if best_depth_seen >= 0 else min_depth_val
                depth_labels = [p[min(chosen_depth, len(p) - 1)] for p in member_paths]
                best_count = Counter(depth_labels).get(dominant, 0) if dominant else 0
                dominant_pct = best_count / cluster_total if cluster_total else 0.0
                coverage = (len(member_paths) + len(member_structural)) / cluster_total
            elif member_structural:
                # No hypernym paths — fall back to dominant structural label
                most_common, count = Counter(member_structural).most_common(1)[0]
                dominant = most_common
                dominant_pct = count / cluster_total if cluster_total else 0.0
                coverage = len(member_structural) / cluster_total
            else:
                dominant = None
                dominant_pct = 0.0
                coverage = 0.0

            # Resolve the path for the dominant synset label (for tooltip display)
            if dominant and "." in dominant:
                try:
                    from nltk.corpus import wordnet as wn
                    syn = wn.synset(dominant)
                    hp = syn.hypernym_paths()
                    if hp:
                        dominant_path = [s.name() for s in min(hp, key=len)]
                except Exception:
                    pass
        else:
            cluster_total = len(member_indices)
            supersenses = [label_by_idx[i] for i in member_indices if i in label_by_idx]
            if supersenses:
                most_common, count = Counter(supersenses).most_common(1)[0]
                dominant = most_common
                dominant_pct = count / cluster_total if cluster_total else 0.0
                coverage = len(supersenses) / cluster_total
                if dominant and "." in dominant:
                    try:
                        from nltk.corpus import wordnet as wn
                        syn = wn.synset(dominant)
                        hp = syn.hypernym_paths()
                        if hp:
                            dominant_path = [s.name() for s in min(hp, key=len)]
                    except Exception:
                        pass
            else:
                dominant_pct = 0.0
                coverage = 0.0

        annotations.append(ClusterAnnotation(
            cluster_id=cid,
            dominant_supersense=dominant,
            dominant_supersense_pct=dominant_pct,
            coverage=coverage,
            dominant_path=dominant_path,
        ))
        if progress_callback and idx == len(unique_clusters) // 2:
            progress_callback(0.75, f"Summarizing cluster {cid}...")
    if progress_callback:
        progress_callback(1.0, "Annotation complete")
    return annotations, valid_indices, labels


def _require_fresh_cluster_state():
    """Return (cluster_state, projection_state) or raise HTTP 400."""
    cluster_state = get_cluster_state()
    if cluster_state is None:
        raise HTTPException(
            status_code=400,
            detail="No clusters computed. Call GET /vocabulary/cluster first."
        )
    if _projection_state is None or cluster_state.model_hash != _projection_state["cache_key"]:
        raise HTTPException(
            status_code=400,
            detail="Cluster state is stale (projection has been refitted). Re-run clustering first."
        )
    return cluster_state, _projection_state


@router.get("/vocabulary/annotate", response_model=VocabularyAnnotationResponse)
async def annotate_vocabulary_clusters(annotator: str = "wordnet", annotator_depth: Optional[int] = None, min_depth: Optional[int] = None, include_structural: bool = False):
    """Annotate clusters using the specified annotator (default: wordnet).

    Requires GET /vocabulary/cluster to have been called first.
    Returns per-cluster dominant labels only — no NMI/ARI metrics.
    Use GET /vocabulary/validate for full external metrics.

    Available annotators: wordnet, mock.

    Raises HTTP 400 if:
    - *annotator* is not a registered key.
    - No clusters have been computed yet.
    - The UMAP was refitted since the last cluster run (model hash mismatch).
    """
    from services.annotation_providers.registry import AnnotationRegistry

    if annotator.lower() not in AnnotationRegistry.list_annotators():
        available = ", ".join(AnnotationRegistry.list_annotators())
        raise HTTPException(
            status_code=400,
            detail=f"Unknown annotator '{annotator}'. Available: {available}",
        )

    cluster_state, proj_state = _require_fresh_cluster_state()

    tracker = get_status_tracker()
    tracker.set_annotating_vocabulary(len(proj_state["token_texts"]))
    loop = asyncio.get_event_loop()
    try:
        annotator_kwargs: dict = {}
        if annotator_depth is not None:
            annotator_kwargs["depth"] = annotator_depth
        if min_depth is not None:
            annotator_kwargs["min_depth"] = min_depth
        if include_structural:
            annotator_kwargs["include_structural"] = True
        annotations, valid_indices, _labels = await loop.run_in_executor(
            None,
            lambda: _get_cluster_annotations(
                cluster_state.labels, proj_state["token_texts"], annotator,
                progress_callback=lambda pct, msg: tracker.set_model_progress(f"Annotating... {msg}", pct),
                annotator_kwargs=annotator_kwargs,
            ),
        )
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    finally:
        tracker.set_ready()

    return VocabularyAnnotationResponse(
        annotator=annotator,
        cluster_annotations=annotations,
        wn_labelled_tokens=len(valid_indices),
        total_tokens=len(proj_state["token_texts"]),
    )


@router.get("/vocabulary/validate", response_model=VocabularyValidationResponse)
async def validate_vocabulary_clusters(annotator: str = "wordnet", annotator_depth: Optional[int] = None, min_depth: Optional[int] = None, include_structural: bool = False):
    """Run NMI/ARI scoring on already-computed clusters.

    Requires GET /vocabulary/cluster to have been called first.
    Returns external metrics (NMI, ARI vs supersenses) plus internal
    metrics (Silhouette, Calinski-Harabasz) and per-cluster supersense annotations.

    Args:
        annotator: Annotation backend to use (default: "wordnet"). Use "mock" for testing.

    Raises HTTP 400 if:
    - No clusters have been computed yet.
    - The UMAP was refitted since the last cluster run (model hash mismatch).
    """
    from sklearn.metrics import (
        silhouette_score, calinski_harabasz_score,
        normalized_mutual_info_score, adjusted_mutual_info_score, adjusted_rand_score,
    )
    import numpy as np

    cluster_state, proj_state = _require_fresh_cluster_state()

    token_texts: list[str] = proj_state["token_texts"]
    positions: np.ndarray = proj_state["positions"]
    cluster_labels: np.ndarray = cluster_state.labels

    loop = asyncio.get_event_loop()

    # Internal metrics on non-noise points
    non_noise_mask = cluster_labels != -1
    n_clusters = cluster_state.n_clusters
    sil = ch = None
    if n_clusters >= 2 and non_noise_mask.sum() >= 10:
        pts = positions[non_noise_mask]
        lbs = cluster_labels[non_noise_mask]
        sample = min(5000, int(non_noise_mask.sum()))
        sil = float(silhouette_score(pts, lbs, sample_size=sample, random_state=55))
        ch = float(calinski_harabasz_score(pts, lbs))

    # Annotations via registry (single call — reuse indices/labels for NMI/AMI/ARI).
    # label_by_idx is built at fixed max_depth inside _get_cluster_annotations so that
    # NMI/AMI/ARI are computed against a depth-consistent reference set independent of
    # per-cluster display depth optimisation (which would introduce circular label leakage).
    tracker = get_status_tracker()
    tracker.set_annotating_vocabulary(len(token_texts))
    annotator_kwargs: dict = {}
    if annotator_depth is not None:
        annotator_kwargs["depth"] = annotator_depth
    if min_depth is not None:
        annotator_kwargs["min_depth"] = min_depth
    if include_structural:
        annotator_kwargs["include_structural"] = True
    try:
        annotations, valid_indices, wn_labels = await loop.run_in_executor(
            None,
            lambda: _get_cluster_annotations(cluster_labels, token_texts, annotator,
                                             annotator_kwargs=annotator_kwargs),
        )
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    finally:
        tracker.set_ready()

    wn_labelled = len(valid_indices)
    wn_pred = cluster_labels[valid_indices]
    wn_mask = wn_pred != -1
    wn_evaluated = int(wn_mask.sum())

    nmi = ami = ari = None
    if wn_evaluated >= 10:
        true_sub = [wn_labels[i] for i in range(len(wn_labels)) if wn_mask[i]]
        pred_sub = wn_pred[wn_mask].tolist()
        nmi = float(normalized_mutual_info_score(true_sub, pred_sub))
        ami = float(adjusted_mutual_info_score(true_sub, pred_sub))
        ari = float(adjusted_rand_score(true_sub, pred_sub))

    metrics = ClusterValidationMetrics(
        nmi=nmi, ami=ami, ari=ari, silhouette=sil, calinski_harabasz=ch,
        n_clusters=n_clusters, noise_fraction=cluster_state.noise_fraction,
        wn_labelled_tokens=wn_labelled,
        wn_evaluated_tokens=wn_evaluated,
    )

    return VocabularyValidationResponse(
        metrics=metrics,
        cluster_annotations=annotations,
    )


# ==================== Generation Trajectory ====================

def _get_cluster_id_for_token(token_id: int) -> int | None:
    """Return the vocabulary cluster ID for a given token ID.

    Uses the exact token_id → cluster_id map built at clustering time.
    Preserves noise labels (-1). Returns None if clustering has not been
    performed or the token is absent from the map.
    """
    try:
        state = get_cluster_state()
        if state is None:
            return None
        return state.token_id_to_cluster.get(token_id)
    except Exception:
        logger.exception("Cluster ID lookup failed for token_id=%s", token_id)
        return None


# Maps vocabulary embedding space parameter names (API values, plural) to the
# canonical step-level tag (singular) used in GenerationStep.embedding_space.
_VOCAB_SPACE_TO_STEP_SPACE: dict[str, str] = {
    "input_embeddings": "input_embedding",
    "last_hidden_states": "last_hidden_state",
}

# Tracks (vocab_space, frozenset(step_spaces)) pairs already warned about so the
# mismatch message fires once per session instead of once per generate call.
_mismatch_warned: set[tuple[str, frozenset]] = set()


def _compute_trajectory_positions(
    steps: list,
    n_neighbors: int = 5,
    min_dist: float = 0.1,
) -> list[list[float] | None]:
    """Compute 3D positions for trajectory steps.

    Routing is determined by each step's embedding_space tag and the vocabulary
    embedding space in use:

    - "input_embedding" steps: always use the exact token_id → vocabulary-index
      lookup. The step embedding is the static matrix row that was used to fit
      the vocabulary UMAP, so transform() would only add approximation error.

    - Contextual steps (e.g. "last_hidden_state") where the vocabulary was fitted
      on the same space: project via transform() into the fitted UMAP space.
      This gives each generated token its geometrically correct contextual position.

    - Contextual steps where the vocabulary was fitted on a different space: fall
      back to the exact token_id lookup and log a warning. Calling transform() with
      the wrong embedding type is geometrically undefined and silently wrong.

    Falls back to per-trajectory fit_transform() when no vocabulary projection
    is available.
    """
    if _projection_state is not None:
        token_id_to_index: dict | None = _projection_state.get("token_id_to_index")
        vocab_embedding_space: str = _projection_state.get("embedding_space", "input_embeddings")
        # Normalise to the singular tag used on GenerationStep.embedding_space
        vocab_step_space: str = _VOCAB_SPACE_TO_STEP_SPACE.get(
            vocab_embedding_space, vocab_embedding_space
        )

        if token_id_to_index is not None:
            vocab_positions: np.ndarray = _projection_state["positions"]
            result: list[list[float] | None] = [None] * len(steps)
            transform_needed: list[tuple[int, list[float]]] = []
            mismatched_spaces: set[str] = set()

            for i, step in enumerate(steps):
                if step.embedding_space == "input_embedding":
                    # Static embedding: exact lookup, no approximation.
                    idx = token_id_to_index.get(step.token.id)
                    result[i] = vocab_positions[idx].tolist() if idx is not None else None
                elif step.embedding is not None:
                    if step.embedding_space == vocab_step_space:
                        # Matching contextual space: project into vocabulary UMAP.
                        transform_needed.append((i, step.embedding))
                    else:
                        # Mismatch: projecting the wrong embedding type into this
                        # UMAP space is geometrically undefined. Fall back to exact
                        # lookup so positions stay consistent with the vocabulary cloud.
                        mismatched_spaces.add(step.embedding_space)
                        idx = token_id_to_index.get(step.token.id)
                        result[i] = vocab_positions[idx].tolist() if idx is not None else None

            if mismatched_spaces:
                warn_key = (vocab_embedding_space, frozenset(mismatched_spaces))
                if warn_key not in _mismatch_warned:
                    _mismatch_warned.add(warn_key)
                    logger.warning(
                        "Embedding space mismatch: vocabulary fitted on '%s' but trajectory "
                        "carries %s. Falling back to exact token-id lookup. "
                        "Re-fit the vocabulary using the same embedding space for contextual positions.",
                        vocab_embedding_space, mismatched_spaces,
                    )

            if transform_needed:
                try:
                    provider = _projection_state["provider"]
                    indices, embeddings_batch = zip(*transform_needed)
                    projected = provider.transform(np.array(embeddings_batch))
                    for idx, pos in zip(indices, projected):
                        result[idx] = pos.tolist()
                except Exception as e:
                    logger.warning("Projection transform() failed for contextual embeddings: %s", e)

            return result

    # No vocabulary projection — fit_transform on this trajectory only
    embeddings = [s.embedding for s in steps if s.embedding is not None]
    embedding_indices = [i for i, s in enumerate(steps) if s.embedding is not None]

    if len(embeddings) < 2:
        logger.warning("Not enough embeddings for UMAP (%d), returning None positions", len(embeddings))
        return [None] * len(steps)

    effective_neighbors = min(n_neighbors, len(embeddings) - 1)
    try:
        positions_3d = reduce_dimensions(
            embeddings=embeddings,
            n_components=3,
            n_neighbors=effective_neighbors,
            min_dist=min_dist,
        )
        result = [None] * len(steps)
        for idx, pos in zip(embedding_indices, positions_3d):
            result[idx] = pos
        return result
    except Exception as e:
        logger.warning("UMAP reduction failed: %s", e)
        return [None] * len(steps)


async def generate_trajectory_stream(
    provider: ModelProvider,
    prompt: str,
    max_tokens: int,
    temperature: float,
    top_k: int,
    top_p: float,
    stop_sequences: Optional[list[str]] = None,
    repetition_window: Optional[int] = None,
) -> AsyncGenerator[str, None]:
    """Stream generation trajectory as Server-Sent Events.
    
    Each event contains a TrajectoryStep with token info, embedding, and 3D position.
    3D positions are computed via UMAP after all tokens are generated.
    Uses the provider's Top-p/k hybrid sampling path for backward-compatible generation.
    """
    try:
        # Determine the active embedding space from global _projection_state if available
        active_space = None
        if _projection_state is not None:
            active_space = _projection_state.get("embedding_space")

        # Generate full trajectory (provider.generate is synchronous)
        # Run in thread pool to avoid blocking
        loop = asyncio.get_running_loop()
        steps = await loop.run_in_executor(
            None,
            lambda: provider.generate(
                prompt=prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                stop_sequences=stop_sequences,
                repetition_window=repetition_window,
                embedding_space=active_space,
            )
        )
        
        # Compute 3D positions via UMAP for all trajectory embeddings
        positions_3d = await loop.run_in_executor(
            None,
            lambda: _compute_trajectory_positions(steps)
        )
        
        # Stream each step as SSE
        for i, step in enumerate(steps):
            # Convert to Pydantic model
            trajectory_step = TrajectoryStep(
                step=step.step,
                token=TokenInfoModel(
                    id=step.token.id,
                    text=step.token.text,
                    logit=step.token.logit,
                    probability=step.token.probability,
                ),
                top_k_tokens=[
                    TokenInfoModel(
                        id=t.id,
                        text=t.text,
                        logit=t.logit,
                        probability=t.probability,
                    )
                    for t in step.top_k_tokens
                ],
                embedding=step.embedding,
                position_3d=positions_3d[i],
                entropy=step.entropy,
                cluster_id=_get_cluster_id_for_token(step.token.id),
            )
            
            # Format as SSE
            event_data = trajectory_step.model_dump_json()
            yield f"event: trajectory_step\ndata: {event_data}\n\n"
            
            # Small delay to allow browser to process
            await asyncio.sleep(0.01)
        
        # Send completion event
        yield f"event: done\ndata: {json.dumps({'status': 'complete', 'total_steps': len(steps)})}\n\n"
        
    except Exception as e:
        logger.exception("Generation stream failed")
        error_data = json.dumps({"error": str(e)})
        yield f"event: error\ndata: {error_data}\n\n"


@router.post("/generate")
async def generate_trajectory(request: GenerateRequest):
    """Stream generation trajectory via Server-Sent Events.
    
    Generates text token-by-token and streams each step with:
    - Selected token and its logit/probability
    - Top-k alternative tokens at each step
    - Token embedding (if available from provider)
    - Top-p/k hybrid sampling controls forwarded to the provider
    
    Events:
    - `trajectory_step`: Each token generation step
    - `done`: Generation complete
    - `error`: Error occurred
    
    Note: Use 'huggingface' provider for real logits. 
    'llama-cpp' returns placeholder values (see ADR documentation).
    """
    try:
        # Prefer huggingface for generation (has real logits)
        provider_name = request.model_provider or DEFAULT_PROVIDER_NAME
        provider = get_model(provider_name)
        
        return StreamingResponse(
            generate_trajectory_stream(
                provider=provider,
                prompt=request.prompt,
                max_tokens=request.max_tokens,
                temperature=request.temperature,
                top_k=request.top_k,
                top_p=request.top_p,
                stop_sequences=request.stop_sequences,
                repetition_window=request.repetition_window,
            ),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",  # Disable nginx buffering
            }
        )
    except ValueError as e:
        logger.exception("Generation failed due to invalid input")
        raise HTTPException(status_code=400, detail=f"Generation failed: {str(e)}")
    except RuntimeError as e:
        logger.exception("Generation failed because the model is unavailable")
        raise HTTPException(status_code=503, detail=f"Generation failed: {str(e)}")
    except Exception as e:
        logger.exception("Generation failed")
        raise HTTPException(status_code=500, detail=f"Generation failed: {str(e)}")


@router.post("/evaluate", response_model=EvaluationResponse)
async def evaluate_clustering_endpoint(request: EvaluationRequest):
    """Evaluate clustering quality against ground truth.

    Computes two external validation metrics:
    - NMI (Normalized Mutual Information):
      NMI(U, V) = I(U; V) / mean(H(U), H(V)), range [0, 1]
    - ARI (Adjusted Rand Index):
      ARI = (RI - E[RI]) / (max(RI) - E[RI]), range [-1, 1]
    """
    try:
        if len(request.predicted_labels) != len(request.ground_truth_labels):
            raise HTTPException(
                status_code=400,
                detail="predicted_labels and ground_truth_labels must have the same length",
            )

        scores = evaluate_clustering(
            predicted_labels=request.predicted_labels,
            ground_truth_labels=request.ground_truth_labels,
        )

        return EvaluationResponse(
            nmi=scores["nmi"],
            ari=scores["ari"],
        )
    except HTTPException:
        raise
    except ValueError as e:
        logger.exception("Evaluation failed due to invalid input")
        raise HTTPException(status_code=400, detail=f"Evaluation failed: {str(e)}")
    except Exception as e:
        logger.exception("Evaluation failed")
        raise HTTPException(status_code=500, detail=f"Evaluation failed: {str(e)}")
