"""
Model Provider Registry
Factory for creating model providers based on configuration.
"""
from typing import Optional
from ..model_provider import ModelProvider
from .llama_cpp import LlamaCppProvider
from .huggingface import HuggingFaceProvider
from .mock import MockProvider
from .sentence_transformers import SentenceTransformerProvider


class ModelRegistry:
    """Registry for model providers."""

    _providers = {
        "llama-cpp": LlamaCppProvider,
        "llama": LlamaCppProvider,
        "huggingface": HuggingFaceProvider,
        "transformers": HuggingFaceProvider,
        "sentence-transformers": SentenceTransformerProvider,
        "sentence": SentenceTransformerProvider,
        "st": SentenceTransformerProvider,
        "mock": MockProvider,
        "fake": MockProvider,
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
    def list_providers(cls) -> list:
        """List available provider types."""
        return list(cls._providers.keys())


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


__all__ = ["ModelRegistry", "get_model_provider", "get_provider"]