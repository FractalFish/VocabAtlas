from fastapi import APIRouter, HTTPException
from api.models import (
    EmbeddingRequest, EmbeddingResponse,
    ClusterRequest, ClusterResponse,
    DimensionalityReductionRequest, DimensionalityReductionResponse,
    HealthResponse
)
from services.model_provider import ModelProvider
from services.providers.registry import get_provider
from services.clustering import cluster_embeddings
from services.dimensionality_reduction import reduce_dimensions
import os


router = APIRouter()

# Global model registry
_model_registry: dict[str, ModelProvider] = {}

# Default model path from environment or placeholder
DEFAULT_MODEL_PATH = os.environ.get("MODEL_PATH", "/models/ggml-gpt2.bin")


def get_model(provider_name: str = "huggingface") -> ModelProvider:
    """Get or initialize a model provider.
    
    Default is 'huggingface' for real semantic embeddings.
    Set MODEL_PROVIDER env var to override, or use 'mock' for testing.
    """
    if provider_name not in _model_registry:
        provider = get_provider(provider_name)
        # Try to load the model (except for mock which doesn't need it)
        if provider_name != "mock":
            try:
                provider.load_model(DEFAULT_MODEL_PATH)
            except Exception:
                # Model not found - will need to be loaded via /load-model endpoint
                pass
        _model_registry[provider_name] = provider
    return _model_registry[provider_name]


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """Check API health status and model availability."""
    # Check if any provider is loaded
    provider_status = None
    model_loaded = False
    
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


@router.post("/embed", response_model=EmbeddingResponse)
async def generate_embedding(request: EmbeddingRequest):
    """Generate embedding for input text."""
    try:
        provider = get_model(request.model_provider or "huggingface")
        
        # Generate embedding
        embedding = provider.embed(request.text)
        
        return EmbeddingResponse(
            embedding=embedding,
            model=provider.model_name,
            provider=request.model_provider or "huggingface",
            dimensions=len(embedding)
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Embedding generation failed: {str(e)}")


@router.post("/embed/batch", response_model=list[EmbeddingResponse])
async def generate_embeddings_batch(requests: list[EmbeddingRequest]):
    """Generate embeddings for multiple texts."""
    responses = []
    
    for req in requests:
        try:
            provider = get_model(req.model_provider or "huggingface")
            embedding = provider.embed(req.text)
            
            responses.append(EmbeddingResponse(
                embedding=embedding,
                model=provider.model_name,
                provider=req.model_provider or "huggingface",
                dimensions=len(embedding)
            ))
        except Exception as e:
            raise HTTPException(
                status_code=500,
                detail=f"Batch embedding failed for text: {req.text[:50]}... Error: {str(e)}"
            )
    
    return responses


@router.post("/cluster", response_model=ClusterResponse)
async def cluster_embeddings_endpoint(request: ClusterRequest):
    """Cluster embeddings using DBSCAN."""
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
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Clustering failed: {str(e)}")


@router.post("/reduce", response_model=DimensionalityReductionResponse)
async def reduce_dimensions_endpoint(request: DimensionalityReductionRequest):
    """Reduce embedding dimensions using UMAP."""
    try:
        coordinates = reduce_dimensions(
            embeddings=request.embeddings,
            n_components=request.n_components,
            n_neighbors=request.n_neighbors,
            min_dist=request.min_dist
        )
        
        original_dim = len(request.embeddings[0]) if request.embeddings else 0
        
        return DimensionalityReductionResponse(
            coordinates=coordinates,
            n_components=request.n_components,
            original_dimensions=original_dim,
            reduced_dimensions=request.n_components
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Dimensionality reduction failed: {str(e)}")


@router.post("/load-model")
async def load_model(provider_name: str = "llama-cpp"):
    """Explicitly load a model provider."""
    try:
        provider = get_provider(provider_name)
        provider.load_model()
        _model_registry[provider_name] = provider
        
        return {"status": "loaded", "provider": provider_name, "model": provider.model_name}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to load model: {str(e)}")
