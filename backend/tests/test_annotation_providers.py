"""
Tests for the annotation provider registry and GET /vocabulary/annotate endpoint.

Provider tests use MockAnnotationProvider so no NLTK data is required.
Endpoint tests inject a synthetic VocabularyCache the same way test_vocabulary_cluster.py does.
"""
import sys
sys.path.insert(0, '/app')

import numpy as np
import pytest
from fastapi.testclient import TestClient

from main import app
from services.annotation_providers.base import AnnotationProvider
from services.annotation_providers.mock import MockAnnotationProvider
from services.annotation_providers.registry import AnnotationRegistry
from services.vocabulary_umap import VocabularyUMAPService, VocabularyCache
from services.vocabulary_clustering import clear_cluster_state

import services.vocabulary_umap as _umap_module

client = TestClient(app)


# ---------------------------------------------------------------------------
# Helpers (mirrors test_vocabulary_cluster.py)
# ---------------------------------------------------------------------------

def _make_clustered_positions(n_per_cluster: int = 20, n_clusters: int = 3) -> np.ndarray:
    rng = np.random.default_rng(7)
    centres = np.array([[0, 0, 0], [10, 10, 10], [-10, -10, -10]], dtype=np.float32)[:n_clusters]
    pts = []
    for c in centres:
        pts.append(c + rng.standard_normal((n_per_cluster, 3)).astype(np.float32) * 0.2)
    return np.vstack(pts)


def _make_cache(positions: np.ndarray, token_texts: list[str] | None = None) -> VocabularyCache:
    n = len(positions)
    texts = token_texts or [f"word{i}" for i in range(n)]
    return VocabularyCache(
        model_hash="anntest1234",
        model_name="test-model",
        token_ids=list(range(n)),
        token_texts=texts,
        positions_3d=positions,
    )


@pytest.fixture(autouse=True)
def reset_cluster_state():
    clear_cluster_state()
    yield
    clear_cluster_state()


@pytest.fixture()
def injected_vocab(monkeypatch):
    positions = _make_clustered_positions()
    real_words = ["cat", "dog", "bird", "fish", "run", "jump", "big", "small"]
    n = len(positions)
    texts = [real_words[i % len(real_words)] for i in range(n)]
    cache = _make_cache(positions, token_texts=texts)
    svc = VocabularyUMAPService.__new__(VocabularyUMAPService)
    svc._cache = cache
    svc._model_hash = cache.model_hash
    monkeypatch.setattr(_umap_module, "_vocabulary_umap_service", svc)
    return cache


# ---------------------------------------------------------------------------
# AnnotationProvider ABC contract
# ---------------------------------------------------------------------------

def test_mock_provider_implements_abc():
    assert issubclass(MockAnnotationProvider, AnnotationProvider)


def test_mock_provider_annotator_label():
    assert MockAnnotationProvider.ANNOTATOR_LABEL


def test_mock_provider_annotate_returns_parallel_lists():
    provider = MockAnnotationProvider()
    tokens = ["cat", "123", "dog", "##ing", "bird"]
    indices, labels = provider.annotate(tokens)
    assert len(indices) == len(labels)
    for idx in indices:
        assert 0 <= idx < len(tokens)


def test_mock_provider_skips_non_alpha():
    provider = MockAnnotationProvider()
    tokens = ["123", "!!", "a", "ok", "hello"]
    indices, labels = provider.annotate(tokens)
    texts = [tokens[i] for i in indices]
    # "a" is alpha but len < 2, "123" and "!!" are non-alpha
    for t in texts:
        assert t.isalpha() and len(t) >= 2


def test_mock_provider_deterministic():
    provider = MockAnnotationProvider()
    tokens = ["cat", "dog", "bird"]
    r1 = provider.annotate(tokens)
    r2 = provider.annotate(tokens)
    assert r1 == r2


# ---------------------------------------------------------------------------
# AnnotationRegistry
# ---------------------------------------------------------------------------

def test_registry_lists_wordnet_and_mock():
    annotators = AnnotationRegistry.list_annotators()
    assert "wordnet" in annotators
    assert "mock" in annotators


def test_registry_create_mock_returns_instance():
    provider = AnnotationRegistry.create("mock")
    assert isinstance(provider, MockAnnotationProvider)


def test_registry_create_unknown_raises_value_error():
    with pytest.raises(ValueError, match="Unknown annotator"):
        AnnotationRegistry.create("nonexistent")


def test_registry_create_case_insensitive():
    provider = AnnotationRegistry.create("MOCK")
    assert isinstance(provider, MockAnnotationProvider)


# ---------------------------------------------------------------------------
# GET /vocabulary/annotate — error cases
# ---------------------------------------------------------------------------

def test_annotate_without_clusters_returns_400():
    response = client.get("/api/vocabulary/annotate")
    assert response.status_code == 400
    assert "cluster" in response.json()["detail"].lower()


def test_annotate_unknown_annotator_returns_400(injected_vocab):
    client.get("/api/vocabulary/cluster?min_cluster_size=5&min_samples=2")
    response = client.get("/api/vocabulary/annotate?annotator=unknown_xyz")
    assert response.status_code == 400
    assert "unknown" in response.json()["detail"].lower()


def test_annotate_stale_cluster_returns_400(injected_vocab, monkeypatch):
    from services.vocabulary_clustering import set_cluster_state, VocabularyClusterState
    stale = np.zeros(len(injected_vocab.token_ids), dtype=int)
    set_cluster_state(VocabularyClusterState(
        labels=stale,
        model_hash="stale_hash",
        n_clusters=1,
        noise_fraction=0.0,
        min_cluster_size=5,
        min_samples=2,
        embedding_space=None,
    ))
    response = client.get("/api/vocabulary/annotate?annotator=mock")
    assert response.status_code == 400
    assert "stale" in response.json()["detail"].lower()


# ---------------------------------------------------------------------------
# GET /vocabulary/annotate — happy path (mock annotator, no NLTK needed)
# ---------------------------------------------------------------------------

def test_annotate_mock_returns_200(injected_vocab):
    client.get("/api/vocabulary/cluster?min_cluster_size=5&min_samples=2")
    response = client.get("/api/vocabulary/annotate?annotator=mock")
    assert response.status_code == 200


def test_annotate_mock_response_schema(injected_vocab):
    client.get("/api/vocabulary/cluster?min_cluster_size=5&min_samples=2")
    data = client.get("/api/vocabulary/annotate?annotator=mock").json()
    assert "annotator" in data
    assert "cluster_annotations" in data
    assert "wn_labelled_tokens" in data
    assert "total_tokens" in data
    assert data["annotator"] == "mock"


def test_annotate_mock_total_tokens_matches_vocab(injected_vocab):
    client.get("/api/vocabulary/cluster?min_cluster_size=5&min_samples=2")
    data = client.get("/api/vocabulary/annotate?annotator=mock").json()
    assert data["total_tokens"] == len(injected_vocab.token_ids)


def test_annotate_mock_annotations_count_matches_clusters(injected_vocab):
    cluster_data = client.get("/api/vocabulary/cluster?min_cluster_size=5&min_samples=2").json()
    ann_data = client.get("/api/vocabulary/annotate?annotator=mock").json()
    assert len(ann_data["cluster_annotations"]) == cluster_data["n_clusters"]


def test_annotate_mock_annotation_schema(injected_vocab):
    client.get("/api/vocabulary/cluster?min_cluster_size=5&min_samples=2")
    data = client.get("/api/vocabulary/annotate?annotator=mock").json()
    for ann in data["cluster_annotations"]:
        assert "cluster_id" in ann
        assert "dominant_supersense" in ann
        assert "dominant_supersense_pct" in ann
        if ann["dominant_supersense"] is not None:
            assert 0.0 <= ann["dominant_supersense_pct"] <= 1.0


def test_annotate_default_annotator_is_wordnet(injected_vocab):
    """Default annotator query param is 'wordnet' — returns 200 (NLTK data may not be installed
    in the test container, so we just verify the route accepts the default)."""
    client.get("/api/vocabulary/cluster?min_cluster_size=5&min_samples=2")
    # We can't guarantee NLTK is available in all test envs; just ensure route resolves
    response = client.get("/api/vocabulary/annotate")
    # 200 (NLTK available), 503 (NLTK corpora missing), or 500 — NOT 400 or 404
    assert response.status_code in (200, 503, 500)
