"""
Tests for the llama.cpp provider behavior without loading models.
"""
# pyright: reportMissingImports=false
import sys

import pytest

sys.path.insert(0, '/app')

from services.providers.llama_cpp import LlamaCppProvider


def test_llama_cpp_provider_initialization_without_model_loaded():
    """Test provider initializes configuration without loading a backend model."""
    provider = LlamaCppProvider(
        model_path="models/tiny.gguf",
        n_ctx=1024,
        n_threads=2,
        n_gpu_layers=0,
        verbose=False,
    )

    assert provider.model_path == "models/tiny.gguf"
    assert provider.n_ctx == 1024
    assert provider.n_threads == 2
    assert provider.n_gpu_layers == 0
    assert provider._model is None
    assert provider._tokenizer is None
    assert not provider.is_ready()


def test_llama_cpp_provider_model_name_property():
    """Test model_name extracts filename and uses llama-cpp prefix."""
    provider = LlamaCppProvider(model_path="models/phi-2-q4.gguf")

    assert provider.model_name == "llama-cpp:phi-2-q4.gguf"


def test_llama_cpp_list_models_survives_unreadable_files(monkeypatch):
    """One bad GGUF file should not fail the entire directory listing."""
    monkeypatch.setenv("LLAMA_MODEL_DIR", "/models")
    monkeypatch.setattr("services.providers.llama_cpp.os.path.isdir", lambda path: True)
    monkeypatch.setattr("services.providers.llama_cpp.os.listdir", lambda path: ["good.gguf", "bad.gguf", "ignore.txt"])

    def fake_getsize(path: str):
        if path.endswith("bad.gguf"):
            raise OSError("permission denied")
        return 1234

    monkeypatch.setattr("services.providers.llama_cpp.os.path.getsize", fake_getsize)

    models = LlamaCppProvider.list_models()

    assert [model.label for model in models] == ["good.gguf", "bad.gguf"]
    assert models[0].used_storage == 1234
    assert models[1].used_storage is None


def test_llama_cpp_embed_raises_runtime_error_when_model_not_loaded():
    """Test embed() raises clear runtime error before model is loaded."""
    provider = LlamaCppProvider(model_path="models/tiny.gguf")

    with pytest.raises(RuntimeError, match="Model not loaded"):
        provider.embed("Hello world")


def test_llama_cpp_generate_raises_runtime_error_when_model_not_loaded():
    """Test generate() raises when no llama.cpp model has been loaded."""
    provider = LlamaCppProvider(model_path="models/tiny.gguf")

    with pytest.raises(RuntimeError, match="Model not loaded"):
        provider.generate(prompt="Test prompt", max_tokens=3)


def test_llama_cpp_placeholder_documentation_mentions_limitations():
    """Test provider docstrings document placeholder/limitation behavior explicitly."""
    get_vocab_doc = LlamaCppProvider.get_vocab_embeddings.__doc__ or ""
    generate_doc = LlamaCppProvider.generate.__doc__ or ""
    top_k_doc = LlamaCppProvider._get_top_k_logits.__doc__ or ""

    combined = "\n".join([get_vocab_doc, generate_doc, top_k_doc]).lower()

    assert "placeholder" in combined or "simplified" in combined
    assert "not" in combined and ("available" in combined or "support" in combined)
