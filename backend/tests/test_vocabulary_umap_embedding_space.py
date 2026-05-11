"""
Tests for embedding-space tracking in VocabularyUMAPService.

These tests verify that:
- The model hash changes when embedding_space changes (cache isolation).
- fit() records the correct embedding_space in VocabularyCache.
- load() looks up the correct cache variant by embedding_space.
- The default embedding_space is "input_embeddings" (backward-compatible).
- ModelProvider.get_vocab_hidden_states() raises NotImplementedError by default.
- GET /vocabulary/positions with force_refit=true bypasses the in-memory cache
  and returns the correct embedding_space in its response (banner-disappear path).
"""
import sys
import numpy as np
import tempfile
from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, '/app')

from services.vocabulary_umap import VocabularyUMAPService, VocabularyCache
from services.model_provider import EmbeddingSpace


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _small_vocab(n: int = 10, dim: int = 8) -> dict:
    """Return a small synthetic vocabulary for fast testing."""
    rng = np.random.default_rng(42)
    return {f"tok_{i}": rng.standard_normal(dim).tolist() for i in range(n)}


# ---------------------------------------------------------------------------
# Hash isolation
# ---------------------------------------------------------------------------

class TestModelHashIsolation:
    def setup_method(self):
        self.service = VocabularyUMAPService(n_components=2, n_neighbors=3)

    def test_same_space_same_hash(self):
        h1 = self.service._compute_model_hash("gpt2", 1000, "input_embeddings")
        h2 = self.service._compute_model_hash("gpt2", 1000, "input_embeddings")
        assert h1 == h2

    def test_different_spaces_produce_different_hashes(self):
        h_input = self.service._compute_model_hash("gpt2", 1000, "input_embeddings")
        h_hidden = self.service._compute_model_hash("gpt2", 1000, "last_hidden_states")
        assert h_input != h_hidden

    def test_default_space_is_input_embeddings(self):
        h_default = self.service._compute_model_hash("gpt2", 1000)
        h_explicit = self.service._compute_model_hash("gpt2", 1000, "input_embeddings")
        assert h_default == h_explicit


# ---------------------------------------------------------------------------
# fit() stores correct embedding_space
# ---------------------------------------------------------------------------

class TestFitEmbeddingSpace:
    def _make_service(self, tmp_path):
        return VocabularyUMAPService(
            n_components=2, n_neighbors=3, cache_dir=tmp_path
        )

    def test_fit_default_records_input_embeddings(self, tmp_path):
        service = self._make_service(tmp_path)
        vocab = _small_vocab()
        cache = service.fit(vocab, "test-model")
        assert cache.embedding_space == "input_embeddings"

    def test_fit_explicit_input_embeddings(self, tmp_path):
        service = self._make_service(tmp_path)
        vocab = _small_vocab()
        cache = service.fit(vocab, "test-model", "input_embeddings")
        assert cache.embedding_space == "input_embeddings"

    def test_fit_last_hidden_states_records_space(self, tmp_path):
        service = self._make_service(tmp_path)
        vocab = _small_vocab()
        cache = service.fit(vocab, "test-model", "last_hidden_states")
        assert cache.embedding_space == "last_hidden_states"

    def test_fit_returns_vocabulary_cache_dataclass(self, tmp_path):
        service = self._make_service(tmp_path)
        vocab = _small_vocab()
        cache = service.fit(vocab, "test-model", "last_hidden_states")
        assert isinstance(cache, VocabularyCache)
        assert cache.positions_3d.shape == (len(vocab), 2)


# ---------------------------------------------------------------------------
# Cache persistence round-trip
# ---------------------------------------------------------------------------

class TestCachePersistence:
    def _make_service(self, tmp_path):
        return VocabularyUMAPService(
            n_components=2, n_neighbors=3, cache_dir=tmp_path
        )

    def test_load_returns_correct_embedding_space(self, tmp_path):
        service = self._make_service(tmp_path)
        vocab = _small_vocab()
        service.fit(vocab, "model-a", "last_hidden_states")

        # Create a fresh service instance to force disk load
        service2 = self._make_service(tmp_path)
        cache = service2.load("model-a", len(vocab), "last_hidden_states")

        assert cache is not None
        assert cache.embedding_space == "last_hidden_states"

    def test_load_mismatched_space_returns_none(self, tmp_path):
        service = self._make_service(tmp_path)
        vocab = _small_vocab()
        # Fit with input_embeddings
        service.fit(vocab, "model-b", "input_embeddings")

        # Try to load as last_hidden_states — should miss
        service2 = self._make_service(tmp_path)
        cache = service2.load("model-b", len(vocab), "last_hidden_states")
        assert cache is None

    def test_two_spaces_cached_independently(self, tmp_path):
        vocab = _small_vocab()

        s1 = self._make_service(tmp_path)
        cache_input = s1.fit(vocab, "model-c", "input_embeddings")

        s2 = self._make_service(tmp_path)
        cache_hidden = s2.fit(vocab, "model-c", "last_hidden_states")

        # Positions should differ (different spaces, different random UMAP seeds
        # produce different layouts; hashes are different so they're separate files)
        assert cache_input.model_hash != cache_hidden.model_hash

    def test_is_fitted_respects_embedding_space(self, tmp_path):
        service = self._make_service(tmp_path)
        vocab = _small_vocab()
        service.fit(vocab, "model-d", "input_embeddings")

        assert service.is_fitted("model-d", len(vocab), "input_embeddings")
        assert not service.is_fitted("model-d", len(vocab), "last_hidden_states")


# ---------------------------------------------------------------------------
# ModelProvider base class
# ---------------------------------------------------------------------------

class TestModelProviderBaseGetVocabHiddenStates:
    def test_base_class_raises_not_implemented_error(self):
        """ModelProvider.get_vocab_hidden_states() raises NotImplementedError by default."""
        from services.model_provider import ModelProvider

        # Use MockProvider as a concrete subclass that does not override the method
        from services.providers.mock import MockProvider
        provider = MockProvider()
        with pytest.raises(NotImplementedError):
            provider.get_vocab_hidden_states()


# ---------------------------------------------------------------------------
# API-level: force_refit bypasses in-memory cache; embedding_space in response
# ---------------------------------------------------------------------------

class TestForceRefitAPIBehavior:
    """
    Validates the route-level guarantee that clicking 'Refit' in the UI
    (force_refit=true) bypasses the in-memory cache and returns the correct
    embedding_space in the response — which is what makes the mismatch banner
    disappear on the frontend.

    Uses MockProvider (no model weights) to exercise the embedding-space
    detection and cache bypass logic without a GPU or network access.
    """

    def setup_method(self):
        from main import app
        self.client = TestClient(app)

    def test_force_refit_false_returns_cached_embedding_space(self, tmp_path):
        """When an in-memory cache with input_embeddings exists and force_refit=false,
        the response echoes the cached embedding_space unchanged."""
        from services.vocabulary_umap import get_vocabulary_umap_service
        import services.vocabulary_umap as _umap_mod

        svc = get_vocabulary_umap_service()
        # Inject a small cache with input_embeddings
        vocab = _small_vocab(n=10, dim=8)
        svc_tmp = VocabularyUMAPService(n_components=2, n_neighbors=3, cache_dir=tmp_path)
        cache = svc_tmp.fit(vocab, "mock-model", "input_embeddings")

        with patch.object(type(svc), 'get_positions', return_value=cache):
            with patch.object(type(svc), 'load', return_value=cache):
                resp = self.client.get(
                    "/api/vocabulary/positions",
                    params={"provider_name": "mock", "model_name": "mock-model", "force_refit": "false"},
                )
        # MockProvider.is_ready() is True, model_name matches → no load needed
        assert resp.status_code == 200
        data = resp.json()
        assert data["embedding_space"] == "input_embeddings"
        assert data["is_cached"] is True

    def test_force_refit_true_bypasses_cache_and_refits(self, tmp_path):
        """force_refit=true must skip the cached result and produce a fresh fit.
        The response must have is_cached=false and the correct embedding_space
        (input_embeddings for MockProvider, which does not override get_vocab_hidden_states).
        This is the mechanism that allows the frontend mismatch banner to clear.
        """
        from services.vocabulary_umap import get_vocabulary_umap_service

        svc = get_vocabulary_umap_service()
        # Inject a stale in-memory cache (simulates old input_embeddings run)
        vocab = _small_vocab(n=10, dim=8)
        svc_tmp = VocabularyUMAPService(n_components=2, n_neighbors=3, cache_dir=tmp_path)
        stale_cache = svc_tmp.fit(vocab, "mock-model", "input_embeddings")
        svc._cache = stale_cache
        svc._model_hash = stale_cache.model_hash

        resp = self.client.get(
            "/api/vocabulary/positions",
            params={"provider_name": "mock", "model_name": "mock-model", "force_refit": "true"},
        )
        assert resp.status_code == 200
        data = resp.json()
        # Confirmed: force_refit bypassed the cache
        assert data["is_cached"] is False
        # MockProvider → embedding_space is input_embeddings (no get_vocab_hidden_states override)
        assert data["embedding_space"] == "input_embeddings"
        # Service in-memory cache updated to the fresh fit
        assert svc._cache is not None
        assert svc._cache.embedding_space == "input_embeddings"
