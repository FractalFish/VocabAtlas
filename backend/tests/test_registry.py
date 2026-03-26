"""
Tests for the model provider registry and factory helpers.
"""
# pyright: reportMissingImports=false
import sys

import pytest

sys.path.insert(0, '/app')

from services.providers.huggingface import HuggingFaceProvider
from services.providers.llama_cpp import LlamaCppProvider
from services.providers.mock import MockProvider
from services.providers.registry import ModelRegistry, get_model_provider, get_provider
from services.providers.sentence_transformers import SentenceTransformerProvider


@pytest.mark.parametrize(
    "provider_type,kwargs,expected_type",
    [
        ("llama-cpp", {"model_path": "models/test.gguf"}, LlamaCppProvider),
        ("huggingface", {"model_path": "gpt2"}, HuggingFaceProvider),
        ("mock", {"embedding_dim": 128, "vocab_size": 256}, MockProvider),
        ("sentence-transformers", {"model_name": "sentence-transformers/all-MiniLM-L6-v2"}, SentenceTransformerProvider),
    ],
)
def test_model_registry_create_returns_expected_provider_type(provider_type, kwargs, expected_type):
    """Test that ModelRegistry.create returns a provider for each supported type."""
    provider = ModelRegistry.create(provider_type, **kwargs)
    assert isinstance(provider, expected_type)


def test_model_registry_list_providers_contains_all_registered_aliases():
    """Test that list_providers exposes all currently registered provider keys."""
    providers = ModelRegistry.list_providers()

    assert isinstance(providers, list)
    assert set(providers) == {
        "llama-cpp",
        "llama",
        "huggingface",
        "transformers",
        "sentence-transformers",
        "sentence",
        "st",
        "mock",
        "fake",
    }


def test_get_provider_factory_returns_provider_instance():
    """Test that get_provider() delegates to the registry factory."""
    provider = get_provider("mock", embedding_dim=64, vocab_size=100)

    assert isinstance(provider, MockProvider)
    assert provider.embedding_dim == 64
    assert provider.vocab_size == 100


def test_get_model_provider_uses_config_dict_for_llama_cpp():
    """Test that get_model_provider builds a provider from config values."""
    config = {
        "provider": "llama-cpp",
        "model_path": "models/tiny.gguf",
        "n_ctx": 1024,
        "n_threads": 2,
    }

    provider = get_model_provider(config)

    assert isinstance(provider, LlamaCppProvider)
    assert provider.model_path == "models/tiny.gguf"
    assert provider.n_ctx == 1024
    assert provider.n_threads == 2


def test_model_registry_create_unknown_provider_raises_value_error():
    """Test that creating an unknown provider type raises a clear error."""
    with pytest.raises(ValueError, match="Unknown provider type"):
        ModelRegistry.create("unknown-provider")


def test_get_provider_unknown_provider_raises_value_error():
    """Test that get_provider propagates unknown provider errors."""
    with pytest.raises(ValueError, match="Unknown provider type"):
        get_provider("not-a-real-provider")
