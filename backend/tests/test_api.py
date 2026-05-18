"""
Tests for API endpoints.
"""
import sys
sys.path.insert(0, '/app')

import pytest
from fastapi.testclient import TestClient
from main import app

client = TestClient(app)


def test_root_endpoint():
    """Test root endpoint returns API info."""
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert "name" in data
    assert "version" in data
    assert data["name"] == "Latent_Lens API"


def test_health_endpoint():
    """Test health check endpoint."""
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert "model_loaded" in data


def test_embed_endpoint():
    """Test embedding generation endpoint."""
    response = client.post("/api/embed", json={
        "text": "Hello, world!",
        "model_provider": "mock"
    })
    assert response.status_code == 200
    data = response.json()
    assert "embedding" in data
    assert "model" in data
    assert "provider" in data
    assert "dimensions" in data
    assert isinstance(data["embedding"], list)
    assert len(data["embedding"]) > 0


def test_embed_batch_endpoint():
    """Test batch embedding endpoint."""
    response = client.post("/api/embed/batch", json=[
        {"text": "Hello", "model_provider": "mock"},
        {"text": "World", "model_provider": "mock"}
    ])
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, list)
    assert len(data) == 2


def test_cluster_endpoint():
    """Test clustering endpoint."""
    # Create sample embeddings (3 points in 3D)
    embeddings = [
        [1.0, 1.0, 1.0],
        [1.1, 1.1, 1.1],
        [-1.0, -1.0, -1.0]
    ]
    
    response = client.post("/api/cluster", json={
        "embeddings": embeddings,
        "min_cluster_size": 2,
        "min_samples": 1
    })
    assert response.status_code == 200
    data = response.json()
    assert "labels" in data
    assert "num_clusters" in data
    assert "num_noise" in data
    assert len(data["labels"]) == 3


def test_reduce_endpoint():
    """Test dimensionality reduction endpoint."""
    # Create sample embeddings (5 points in 10D)
    embeddings = [
        [1.0] * 10,
        [1.1] * 10,
        [1.2] * 10,
        [-1.0] * 10,
        [-1.1] * 10
    ]
    
    response = client.post("/api/reduce", json={
        "embeddings": embeddings,
        "n_components": 3,
        "n_neighbors": 3
    })
    assert response.status_code == 200
    data = response.json()
    assert "coordinates" in data
    assert "n_components" in data
    assert "original_dimensions" in data
    assert len(data["coordinates"]) == 5
    assert all(len(coord) == 3 for coord in data["coordinates"])


def test_load_model_endpoint():
    """Test model loading endpoint."""
    response = client.post("/api/load-model", json={"provider_name": "mock"})
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert "provider" in data


def test_embed_invalid_provider():
    """Test embedding with invalid provider."""
    response = client.post("/api/embed", json={
        "text": "test",
        "model_provider": "nonexistent"
    })
    # Should fail with invalid provider
    assert response.status_code == 500


def test_model_info_mock():
    """Mock provider returns full metadata without loading the model."""
    response = client.get("/api/model-info?provider=mock&model_id=mock")
    assert response.status_code == 200
    data = response.json()
    assert data["model_id"] == "mock"
    assert data["provider"] == "mock"
    assert data["vocab_size"] == 50257
    assert data["architecture"] == "MockCausalLM"
    assert data["used_storage"] == 117_000_000 * 4
    assert data["compatible"] is True
    assert data["gated"] is False
    assert isinstance(data["compat_warnings"], list)
    assert len(data["compat_warnings"]) == 0


def test_model_info_does_not_touch_model_registry():
    """model-info must never load a model into the inference registry."""
    from api.routes import _model_registry
    registry_snapshot = set(_model_registry.keys())
    client.get("/api/model-info?provider=mock&model_id=mock")
    assert set(_model_registry.keys()) == registry_snapshot


def test_model_info_unknown_provider():
    """Unknown provider returns 404."""
    response = client.get("/api/model-info?provider=nonexistent&model_id=gpt2")
    assert response.status_code == 404


def test_model_info_response_shape():
    """Response always includes all required fields."""
    response = client.get("/api/model-info?provider=mock&model_id=mock")
    data = response.json()
    for field in ["model_id", "provider", "vocab_size", "architecture", "hidden_size",
                  "num_parameters", "used_storage", "max_position_embeddings", "gated", "compatible", "compat_warnings"]:
        assert field in data, f"Missing field: {field}"


def test_list_projections():
    """GET /api/projections returns list of projection methods with parameter schemas."""
    response = client.get("/api/projections")
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, list)
    assert len(data) > 0
    keys = [m["key"] for m in data]
    assert "umap" in keys
    assert "pca" in keys
    for method in data:
        assert "key" in method
        assert "label" in method
        assert "parameters" in method
        for param in method["parameters"]:
            assert "key" in param
            assert "label" in param
            assert "type" in param


def test_list_projections_umap_schema():
    """UMAP projection schema exposes n_neighbors, min_dist, and metric parameters."""
    response = client.get("/api/projections")
    data = response.json()
    umap = next(m for m in data if m["key"] == "umap")
    param_keys = [p["key"] for p in umap["parameters"]]
    assert "n_neighbors" in param_keys
    assert "min_dist" in param_keys
    assert "metric" in param_keys


def test_list_models_includes_used_storage():
    """Model chooser list includes storage size metadata when available."""
    response = client.get("/api/models?provider=mock")
    assert response.status_code == 200
    data = response.json()
    assert data[0]["used_storage"] == 117_000_000 * 4


# ==================== Status Tracker Tests ====================

def test_status_endpoint_initial_state():
    """Test /api/status returns idle state when tracker is reset."""
    from services.status_tracker import get_status_tracker
    get_status_tracker().set_idle()

    response = client.get("/api/status")
    assert response.status_code == 200
    data = response.json()
    assert data["stage"] == "idle"
    assert "message" in data
    assert "progress" in data


def test_status_after_mock_model_load():
    """Test /api/status reflects model loading transitions (ready after load)."""
    # Before loading — should be idle or ready (depends on previous tests)
    response = client.post("/api/load-model", json={"provider_name": "mock"})
    assert response.status_code == 200

    response = client.get("/api/status")
    data = response.json()
    assert data["stage"] == "ready"
    assert data["message"] == "Ready"
    assert data["error"] is None
    assert data["progress"] == 1.0


def test_status_error_on_invalid_provider_load():
    """Test /api/status shows error stage after failed model load."""
    # Use a valid provider with a nonexistent model path to trigger a real load failure
    response = client.post("/api/load-model", json={"provider_name": "huggingface", "model_path": "nonexistent/model"})
    assert response.status_code == 500

    response = client.get("/api/status")
    data = response.json()
    assert data["stage"] == "error"
    assert data["error"] is not None


def test_status_error_on_unsupported_vocabulary_load():
    """Test /api/status shows error after vocabulary load failure."""
    # Use huggingface with a nonexistent model to trigger load failure
    response = client.get("/api/vocabulary/positions?provider_name=huggingface&model_name=nonexistent/model")
    # May be 500 or 503 depending on error type
    assert response.status_code in (500, 503)

    response = client.get("/api/status")
    data = response.json()
    assert data["stage"] == "error"
    assert data["error"] is not None


@pytest.mark.skip(reason="SSE streaming endpoint requires async test infrastructure")
def test_status_stream_endpoint():
    """Test /api/status/stream returns SSE content type."""
    response = client.get("/api/status/stream")
    assert response.status_code == 200
    assert response.headers["content-type"] == "text/event-stream; charset=utf-8"


def test_status_response_shape():
    """Test /api/status response includes all required fields (stage, message, progress, detail, error, model_name, vocab_size)."""
    response = client.get("/api/status")
    data = response.json()
    for field in ["stage", "message", "progress", "error", "model_name", "vocab_size"]:
        assert field in data, f"Missing field: {field}"


def test_status_progress_null_for_indeterminate_loading():
    """Test that loading_model stage can have progress=None (indeterminate)."""
    from services.status_tracker import get_status_tracker
    
    tracker = get_status_tracker()
    tracker.set_loading_model("test-model")
    tracker.set_model_progress("Loading model files... (10s elapsed)")

    response = client.get("/api/status")
    data = response.json()
    assert data["stage"] == "loading_model"
    assert data["progress"] is None
    assert data["message"] == "Loading model files... (10s elapsed)"

    # Clean up
    tracker.set_ready()


# ==================== Cache Management Tests ====================

from unittest.mock import patch, MagicMock
from datetime import datetime


def _make_mock_repo(repo_id, size_bytes=500_000_000, last_accessed=None, revisions=1):
    """Create a mock CachedRepoInfo with the given properties."""
    repo = MagicMock()
    repo.repo_id = repo_id
    repo.repo_type = "model"
    repo.size_on_disk = size_bytes
    repo.last_accessed = last_accessed or datetime.now()
    revs = []
    for i in range(revisions):
        rev = MagicMock()
        rev.commit_hash = f"abc123_{i}"
        revs.append(rev)
    repo.revisions = frozenset(revs)
    return repo


def _make_mock_cache_info(repos=None, total_size=0):
    """Create a mock HFCacheInfo with the given repos."""
    info = MagicMock()
    info.repos = repos or []
    info.size_on_disk = total_size
    info.delete_revisions = MagicMock()
    strat = MagicMock()
    strat.expected_freed_size = 100_000_000
    strat.expected_freed_size_str = "100.0M"
    info.delete_revisions.return_value = strat
    return info


@patch("huggingface_hub.scan_cache_dir")
@patch("api.routes.evict_vocabulary_cache")
def test_delete_cached_model_success(mock_evict, mock_scan):
    """DELETE /api/models/cache removes repo and returns freed info."""
    repo = _make_mock_repo("test-org/test-model", size_bytes=500_000_000)
    mock_scan.return_value = _make_mock_cache_info([repo], total_size=500_000_000)
    mock_evict.return_value = (0, 0)  # no UMAP files

    response = client.delete("/api/models/cache?repo_id=test-org/test-model")
    assert response.status_code == 200
    data = response.json()
    assert data["repo_id"] == "test-org/test-model"
    assert data["freed_bytes"] == 100_000_000
    assert data["revision_count"] == 1
    assert "freed_size_str" in data


@patch("huggingface_hub.scan_cache_dir")
def test_delete_cached_model_not_found(mock_scan):
    """DELETE returns 404 when repo is not in cache."""
    mock_scan.return_value = _make_mock_cache_info([], total_size=0)

    response = client.delete("/api/models/cache?repo_id=nonexistent/model")
    assert response.status_code == 404
    assert "not found" in response.json()["detail"].lower()


@patch("huggingface_hub.scan_cache_dir")
@patch("api.routes.evict_vocabulary_cache")
def test_delete_cached_model_with_umap_cleanup(mock_evict, mock_scan):
    """DELETE also cleans UMAP/projection cache files."""
    repo = _make_mock_repo("test-org/test-model", size_bytes=500_000_000)
    mock_scan.return_value = _make_mock_cache_info([repo], total_size=500_000_000)
    mock_evict.return_value = (3, 936_000)  # 3 UMAP files, ~0.9MB

    response = client.delete("/api/models/cache?repo_id=test-org/test-model")
    assert response.status_code == 200
    data = response.json()
    assert data["umap_files_removed"] == 3
    assert "UMAP" in data["freed_size_str"]
    mock_evict.assert_called_once_with("test-org/test-model")


@patch("huggingface_hub.scan_cache_dir")
def test_delete_cached_model_failed_deletion(mock_scan):
    """DELETE returns 500 when deletion fails."""
    repo = _make_mock_repo("test-org/test-model")
    info = _make_mock_cache_info([repo], 500_000_000)
    info.delete_revisions.return_value.execute.side_effect = OSError("Permission denied")
    mock_scan.return_value = info

    response = client.delete("/api/models/cache?repo_id=test-org/test-model")
    assert response.status_code == 500


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
