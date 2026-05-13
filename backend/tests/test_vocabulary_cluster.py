"""
Tests for GET /vocabulary/cluster and GET /vocabulary/validate endpoints.

These endpoints require a fitted vocabulary UMAP in memory. Tests inject a
synthetic VocabularyCache directly into the global service instance so no model
weights are needed.
"""
import sys
sys.path.insert(0, '/app')

import numpy as np
import pytest
from fastapi.testclient import TestClient

from main import app
from services.vocabulary_umap import VocabularyUMAPService, VocabularyCache, get_vocabulary_umap_service
from services.vocabulary_clustering import (
    clear_cluster_state,
    get_cluster_state,
    set_cluster_state,
    VocabularyClusterState,
    _get_state_path,
    _load_state_from_disk,
)

import services.vocabulary_umap as _umap_module

client = TestClient(app)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_clustered_positions(n_per_cluster: int = 20, n_clusters: int = 3, noise: float = 0.2) -> np.ndarray:
    """Generate 3D points that form clearly separated clusters."""
    rng = np.random.default_rng(42)
    centres = np.array([[0, 0, 0], [10, 10, 10], [-10, -10, -10]], dtype=np.float32)[:n_clusters]
    pts = []
    for c in centres:
        pts.append(c + rng.standard_normal((n_per_cluster, 3)).astype(np.float32) * noise)
    return np.vstack(pts)


def _make_cache(positions: np.ndarray, token_texts: list[str] | None = None) -> VocabularyCache:
    n = len(positions)
    texts = token_texts or [f"tok_{i}" for i in range(n)]
    return VocabularyCache(
        model_hash="test1234abcd",
        model_name="test-model",
        token_ids=list(range(n)),
        token_texts=texts,
        positions_3d=positions,
    )


@pytest.fixture(autouse=True)
def reset_cluster_state():
    """Clear server-side cluster state between tests."""
    clear_cluster_state()
    yield
    clear_cluster_state()


@pytest.fixture()
def injected_vocab(monkeypatch):
    """Inject a synthetic VocabularyCache into the global UMAP service."""
    positions = _make_clustered_positions(n_per_cluster=20, n_clusters=3)
    cache = _make_cache(positions)

    svc = VocabularyUMAPService.__new__(VocabularyUMAPService)
    svc._cache = cache
    svc._model_hash = cache.model_hash

    monkeypatch.setattr(_umap_module, "_vocabulary_umap_service", svc)
    return cache


@pytest.fixture()
def injected_vocab_words(monkeypatch):
    """Inject a cache with real English words so WordNet can label some of them."""
    # 3 tight clusters × 20 pts each
    positions = _make_clustered_positions(n_per_cluster=20, n_clusters=3)
    n = len(positions)
    # Mix of real words and synthetic tokens
    real_words = [
        "cat", "dog", "bird", "fish", "horse", "cow", "pig", "fox",
        "run", "jump", "walk", "swim", "fly", "eat", "sleep", "talk",
        "big", "small", "fast", "slow",
    ]
    texts = []
    for i in range(n):
        texts.append(real_words[i % len(real_words)])

    cache = _make_cache(positions, token_texts=texts)
    svc = VocabularyUMAPService.__new__(VocabularyUMAPService)
    svc._cache = cache
    svc._model_hash = cache.model_hash

    monkeypatch.setattr(_umap_module, "_vocabulary_umap_service", svc)
    return cache


# ---------------------------------------------------------------------------
# /vocabulary/cluster — error cases
# ---------------------------------------------------------------------------

def test_cluster_requires_vocabulary_fitted():
    """Returns 400 if no vocabulary UMAP is fitted."""
    import services.vocabulary_umap as mod
    original = mod._vocabulary_umap_service
    # Ensure no service is set
    mod._vocabulary_umap_service = None
    try:
        response = client.get("/api/vocabulary/cluster")
    finally:
        mod._vocabulary_umap_service = original
    assert response.status_code == 400
    assert "not fitted" in response.json()["detail"].lower()


# ---------------------------------------------------------------------------
# /vocabulary/cluster — happy path
# ---------------------------------------------------------------------------

def test_cluster_returns_200_with_vocab(injected_vocab):
    response = client.get("/api/vocabulary/cluster?min_cluster_size=5&min_samples=2")
    assert response.status_code == 200


def test_cluster_response_schema(injected_vocab):
    response = client.get("/api/vocabulary/cluster?min_cluster_size=5&min_samples=2")
    data = response.json()
    assert "n_clusters" in data
    assert "noise_fraction" in data
    assert "clusters" in data
    assert "token_cluster_ids" in data
    assert "total_tokens" in data
    assert "min_cluster_size" in data
    assert "min_samples" in data


def test_cluster_total_tokens_matches_vocab(injected_vocab):
    response = client.get("/api/vocabulary/cluster?min_cluster_size=5&min_samples=2")
    data = response.json()
    assert data["total_tokens"] == len(injected_vocab.token_ids)


def test_cluster_token_cluster_ids_length(injected_vocab):
    response = client.get("/api/vocabulary/cluster?min_cluster_size=5&min_samples=2")
    data = response.json()
    assert len(data["token_cluster_ids"]) == len(injected_vocab.token_ids)


def test_cluster_finds_clusters_in_separable_data(injected_vocab):
    """Three tightly packed, well-separated groups should form ≥1 cluster."""
    response = client.get("/api/vocabulary/cluster?min_cluster_size=5&min_samples=2")
    data = response.json()
    assert data["n_clusters"] >= 1


def test_cluster_noise_fraction_is_valid(injected_vocab):
    response = client.get("/api/vocabulary/cluster?min_cluster_size=5&min_samples=2")
    data = response.json()
    assert 0.0 <= data["noise_fraction"] <= 1.0


def test_cluster_info_has_required_fields(injected_vocab):
    response = client.get("/api/vocabulary/cluster?min_cluster_size=5&min_samples=2")
    data = response.json()
    for cluster in data["clusters"]:
        assert "id" in cluster
        assert "size" in cluster
        assert "top_tokens" in cluster
        assert cluster["size"] > 0


def test_cluster_params_reflected_in_response(injected_vocab):
    response = client.get("/api/vocabulary/cluster?min_cluster_size=8&min_samples=3")
    data = response.json()
    assert data["min_cluster_size"] == 8
    assert data["min_samples"] == 3


# ---------------------------------------------------------------------------
# /vocabulary/validate — error cases
# ---------------------------------------------------------------------------

def test_validate_requires_clusters_computed():
    """Returns 400 if no cluster state exists."""
    response = client.get("/api/vocabulary/validate?annotator=mock")
    assert response.status_code == 400
    assert "cluster" in response.json()["detail"].lower()


def test_validate_returns_400_on_stale_cluster_state(injected_vocab, monkeypatch):
    """Returns 400 if cluster state model_hash doesn't match the current vocab."""
    from services.vocabulary_clustering import set_cluster_state, VocabularyClusterState

    stale_labels = np.zeros(len(injected_vocab.token_ids), dtype=int)
    set_cluster_state(VocabularyClusterState(
        labels=stale_labels,
        model_hash="completely_different_hash",
        n_clusters=1,
        noise_fraction=0.0,
        min_cluster_size=5,
        min_samples=2,
        embedding_space=None,
    ))

    response = client.get("/api/vocabulary/validate?annotator=mock")
    assert response.status_code == 400
    assert "stale" in response.json()["detail"].lower()


# ---------------------------------------------------------------------------
# /vocabulary/validate — happy path (cluster → validate round-trip)
# ---------------------------------------------------------------------------

def test_validate_after_cluster_returns_200(injected_vocab_words):
    client.get("/api/vocabulary/cluster?min_cluster_size=5&min_samples=2")
    response = client.get("/api/vocabulary/validate?annotator=mock")
    assert response.status_code == 200


def test_validate_response_schema(injected_vocab_words):
    client.get("/api/vocabulary/cluster?min_cluster_size=5&min_samples=2")
    data = client.get("/api/vocabulary/validate?annotator=mock").json()
    assert "metrics" in data
    assert "cluster_annotations" in data


def test_validate_metrics_schema(injected_vocab_words):
    client.get("/api/vocabulary/cluster?min_cluster_size=5&min_samples=2")
    metrics = client.get("/api/vocabulary/validate?annotator=mock").json()["metrics"]
    for field in ("n_clusters", "noise_fraction", "wn_labelled_tokens", "wn_evaluated_tokens"):
        assert field in metrics
    assert metrics["n_clusters"] >= 0
    assert 0.0 <= metrics["noise_fraction"] <= 1.0


def test_validate_cluster_annotations_present(injected_vocab_words):
    client.get("/api/vocabulary/cluster?min_cluster_size=5&min_samples=2")
    data = client.get("/api/vocabulary/validate?annotator=mock").json()
    # One annotation per non-noise cluster
    n_clusters = data["metrics"]["n_clusters"]
    assert len(data["cluster_annotations"]) == n_clusters


def test_validate_cluster_annotation_schema(injected_vocab_words):
    client.get("/api/vocabulary/cluster?min_cluster_size=5&min_samples=2")
    data = client.get("/api/vocabulary/validate?annotator=mock").json()
    for ann in data["cluster_annotations"]:
        assert "cluster_id" in ann
        assert "dominant_supersense" in ann
        assert "dominant_supersense_pct" in ann
        if ann["dominant_supersense"] is not None:
            assert 0.0 <= ann["dominant_supersense_pct"] <= 1.0


def test_validate_silhouette_present_when_enough_clusters(injected_vocab_words):
    """Silhouette and CH scores should be computed when ≥2 clusters exist."""
    client.get("/api/vocabulary/cluster?min_cluster_size=5&min_samples=2")
    metrics = client.get("/api/vocabulary/validate?annotator=mock").json()["metrics"]
    n = metrics["n_clusters"]
    if n >= 2:
        assert metrics["silhouette"] is not None
        assert metrics["calinski_harabasz"] is not None


def test_validate_uses_stored_cluster_state_without_recluster(injected_vocab_words):
    """Second validate call uses same stored state — n_clusters unchanged."""
    client.get("/api/vocabulary/cluster?min_cluster_size=5&min_samples=2")
    r1 = client.get("/api/vocabulary/validate?annotator=mock").json()
    r2 = client.get("/api/vocabulary/validate?annotator=mock").json()
    assert r1["metrics"]["n_clusters"] == r2["metrics"]["n_clusters"]


# ---------------------------------------------------------------------------
# Cluster state persistence across workers
# ---------------------------------------------------------------------------

def test_cluster_state_persists_to_disk():
    """set_cluster_state writes to disk."""
    labels = np.array([0, 0, 1, -1], dtype=int)
    state = VocabularyClusterState(
        labels=labels,
        model_hash="test_hash_1234",
        n_clusters=2,
        noise_fraction=0.25,
        min_cluster_size=5,
        min_samples=2,
        embedding_space="positions_3d",
    )
    set_cluster_state(state)

    path = _get_state_path()
    assert path.exists(), "Cluster state should be saved to disk"

    # Clean up
    clear_cluster_state()


def test_cluster_state_loads_from_disk_when_memory_empty():
    """get_cluster_state loads from disk when in-memory state is None."""
    labels = np.array([0, 0, 1, -1], dtype=int)
    state = VocabularyClusterState(
        labels=labels,
        model_hash="test_hash_5678",
        n_clusters=2,
        noise_fraction=0.25,
        min_cluster_size=5,
        min_samples=2,
        embedding_space="positions_3d",
    )
    set_cluster_state(state)

    # Simulate worker restart: clear in-memory state only
    import services.vocabulary_clustering as _vc
    with _vc._cluster_lock:
        _vc._cluster_state = None

    # get_cluster_state should load from disk
    loaded = get_cluster_state()
    assert loaded is not None
    assert loaded.model_hash == "test_hash_5678"
    assert loaded.n_clusters == 2
    np.testing.assert_array_equal(loaded.labels, labels)

    # Clean up
    clear_cluster_state()


def test_clear_cluster_state_removes_from_disk():
    """clear_cluster_state removes persisted state from disk."""
    labels = np.array([0, 1, -1], dtype=int)
    state = VocabularyClusterState(
        labels=labels,
        model_hash="test_hash_9999",
        n_clusters=2,
        noise_fraction=0.33,
        min_cluster_size=5,
        min_samples=2,
        embedding_space=None,
    )
    set_cluster_state(state)
    assert _get_state_path().exists()

    clear_cluster_state()
    assert not _get_state_path().exists(), "Cluster state file should be deleted"
    assert get_cluster_state() is None


def test_cluster_state_round_trip_preserves_all_fields():
    """Serialization round-trip preserves all VocabularyClusterState fields."""
    labels = np.array([0, 0, 1, 1, 2, -1, -1], dtype=int)
    original = VocabularyClusterState(
        labels=labels,
        model_hash="round_trip_hash",
        n_clusters=3,
        noise_fraction=0.2857,
        min_cluster_size=10,
        min_samples=5,
        embedding_space="last_hidden_states",
    )

    set_cluster_state(original)

    # Simulate worker restart
    import services.vocabulary_clustering as _vc
    with _vc._cluster_lock:
        _vc._cluster_state = None

    loaded = get_cluster_state()
    assert loaded is not None
    np.testing.assert_array_equal(loaded.labels, original.labels)
    assert loaded.model_hash == original.model_hash
    assert loaded.n_clusters == original.n_clusters
    assert loaded.noise_fraction == original.noise_fraction
    assert loaded.min_cluster_size == original.min_cluster_size
    assert loaded.min_samples == original.min_samples
    assert loaded.embedding_space == original.embedding_space

    clear_cluster_state()


def test_cluster_state_invalidation_on_umap_refit(injected_vocab):
    """UMAP refit clears cluster state, requiring re-clustering."""
    # First cluster
    r1 = client.get("/api/vocabulary/cluster?min_cluster_size=5&min_samples=2")
    assert r1.status_code == 200

    # Validate should work
    r2 = client.get("/api/vocabulary/validate?annotator=mock")
    assert r2.status_code == 200

    # Simulate UMAP refit (this calls clear_cluster_state)
    clear_cluster_state()

    # Validate should now fail with stale state
    r3 = client.get("/api/vocabulary/validate?annotator=mock")
    assert r3.status_code == 400
    assert "cluster" in r3.json()["detail"].lower()
