"""
Model Provider Registry
Factory for creating model providers based on configuration.
"""
from typing import Optional, List
from ..model_provider import ModelProvider, ModelInfo, ModelMeta, ProviderInfo
from .llama_cpp import LlamaCppProvider
from .huggingface import HuggingFaceProvider
from .mock import MockProvider
from .sentence_transformers import SentenceTransformerProvider


class ModelRegistry:
    """Registry for model providers."""

    # Canonical provider names only (no duplicates/aliases)
    _providers = {
        "llama-cpp": LlamaCppProvider,
        "huggingface": HuggingFaceProvider,
        "sentence-transformers": SentenceTransformerProvider,
        "mock": MockProvider,
    }

    @classmethod
    def create(cls, provider_type: str, **kwargs) -> ModelProvider:
        """Create a model provider instance.
        
        Args:
            provider_type: Type of provider ('llama-cpp', 'huggingface')
            **kwargs: Additional arguments passed to provider
            
        Returns:
            ModelProvider instance
        """
        provider_type = provider_type.lower()
        
        if provider_type not in cls._providers:
            available = ", ".join(cls._providers.keys())
            raise ValueError(
                f"Unknown provider type: '{provider_type}'. "
                f"Available: {available}"
            )
        
        provider_cls = cls._providers[provider_type]
        return provider_cls(**kwargs)

    @classmethod
    def list_providers(cls) -> List[str]:
        """List available provider types."""
        return list(cls._providers.keys())

    @classmethod
    def list_providers_with_info(cls) -> List[ProviderInfo]:
        """List available providers with metadata."""
        results = []
        for key, provider_cls in cls._providers.items():
            info = provider_cls.get_provider_info()
            results.append(ProviderInfo(value=key, label=info.label))
        return results

    @classmethod
    def model_meta(cls, provider_type: str, model_id: str) -> Optional[ModelMeta]:
        """Return lightweight model metadata without loading weights."""
        provider_type = provider_type.lower()
        if provider_type not in cls._providers:
            return None
        return cls._providers[provider_type].model_meta(model_id)

    @classmethod
    def list_models(cls, provider_type: str, offset: int = 0, limit: int = 20, search: str = None) -> List[ModelInfo]:
        """List available models for a provider.
        
        Args:
            provider_type: Type of provider
            offset: Number of models to skip (for pagination)
            limit: Maximum number of models to return
            search: Optional search query to filter models
            
        Returns:
            List of ModelInfo objects
        """
        provider_type = provider_type.lower()
        
        if provider_type not in cls._providers:
            return []
        
        provider_cls = cls._providers[provider_type]
        return provider_cls.list_models(offset=offset, limit=limit, search=search)


def get_model_provider(config: dict) -> ModelProvider:
    """Get model provider from configuration dict.
    
    Expected config keys:
        - provider: str ('llama-cpp' or 'huggingface')
        - model_path: str (path to model)
        - Additional provider-specific kwargs
        
    Args:
        config: Configuration dictionary
        
    Returns:
        ModelProvider instance
    """
    provider = ModelRegistry.create(
        provider_type=config.get("provider", "llama-cpp"),
        model_path=config.get("model_path", ""),
        **{k: v for k, v in config.items() if k not in ["provider", "model_path"]}
    )
    return provider


def get_provider(provider_type: str, **kwargs) -> ModelProvider:
    """Simple factory function to get a model provider.
    
    Args:
        provider_type: Type of provider ('llama-cpp', 'huggingface')
        **kwargs: Additional arguments passed to provider
        
    Returns:
        ModelProvider instance
    """
    return ModelRegistry.create(provider_type, **kwargs)


__all__ = ["ModelRegistry", "ModelMeta", "get_model_provider", "get_provider"]