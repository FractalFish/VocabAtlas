"""
Tests for the Hugging Face provider behavior without loading models.
"""
# pyright: reportMissingImports=false
import sys

import pytest

sys.path.insert(0, '/app')

from services.providers.huggingface import HuggingFaceProvider


def test_huggingface_provider_initialization_without_model_loaded():
    """Test provider initializes with metadata but no loaded model/tokenizer."""
    provider = HuggingFaceProvider(model_path="gpt2", device="cpu", dtype="float32")

    assert provider.model_path == "gpt2"
    assert provider.device == "cpu"
    assert provider.dtype_name == "float32"
    assert provider._model is None
    assert provider._tokenizer is None
    assert not provider.is_ready()


def test_huggingface_provider_model_name_property():
    """Test model_name returns expected prefixed Hugging Face identifier."""
    provider = HuggingFaceProvider(model_path="meta-llama/Llama-2-7b")

    assert provider.model_name == "hf:meta-llama/Llama-2-7b"


def test_huggingface_embed_raises_runtime_error_when_model_not_loaded():
    """Test embed() fails fast when called before model loading."""
    provider = HuggingFaceProvider(model_path="gpt2")

    with pytest.raises(RuntimeError, match="Model not loaded"):
        provider.embed("Hello world")


def test_huggingface_get_vocab_embeddings_raises_runtime_error_when_model_not_loaded():
    """Test get_vocab_embeddings() raises when model/tokenizer are unavailable."""
    provider = HuggingFaceProvider(model_path="gpt2")

    with pytest.raises(RuntimeError, match="Model not loaded"):
        provider.get_vocab_embeddings()


def test_huggingface_get_vocab_hidden_states_raises_runtime_error_when_model_not_loaded():
    """Test get_vocab_hidden_states() raises when model/tokenizer are unavailable."""
    provider = HuggingFaceProvider(model_path="gpt2")

    with pytest.raises(RuntimeError, match="Model not loaded"):
        provider.get_vocab_hidden_states()


def test_huggingface_generate_raises_runtime_error_when_model_not_loaded():
    """Test generate() fails when called without a loaded model."""
    provider = HuggingFaceProvider(model_path="gpt2")

    with pytest.raises(RuntimeError, match="Model not loaded"):
        provider.generate(prompt="Once upon a time", max_tokens=5)
