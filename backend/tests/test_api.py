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
    response = client.post("/api/load-model?provider_name=mock")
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


def test_embed_default_provider():
    """Test embedding without specifying provider uses sentence-transformers by default."""
    response = client.post("/api/embed", json={
        "text": "Hello, world!"
    })
    assert response.status_code == 200
    data = response.json()
    # Default provider is sentence-transformers (set in EmbeddingRequest and DEFAULT_PROVIDER)
    assert data["provider"] == "sentence-transformers"


def test_embed_batch_default_provider():
    """Test batch embedding without specifying provider uses sentence-transformers by default."""
    response = client.post("/api/embed/batch", json=[
        {"text": "Hello"},
        {"text": "World"}
    ])
    assert response.status_code == 200
    data = response.json()
    assert len(data) == 2
    # Default provider is sentence-transformers
    assert data[0]["provider"] == "sentence-transformers"
    assert data[1]["provider"] == "sentence-transformers"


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


def test_list_models_includes_used_storage():
    """Model chooser list includes storage size metadata when available."""
    response = client.get("/api/models?provider=mock")
    assert response.status_code == 200
    data = response.json()
    assert data[0]["used_storage"] == 117_000_000 * 4


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
