"""
Tests for the mock model provider.
"""
import sys
sys.path.insert(0, '/app')

from services.providers.mock import MockProvider


def test_mock_provider_initialization():
    """Test that mock provider initializes correctly."""
    provider = MockProvider(embedding_dim=768, vocab_size=50257)
    assert provider.embedding_dim == 768
    assert provider.vocab_size == 50257
    assert provider.model_name == "mock:random-embeddings"
    assert provider.is_ready()


def test_mock_provider_embed():
    """Test that mock provider generates embeddings."""
    provider = MockProvider(embedding_dim=768)
    
    embedding = provider.embed("Hello, world!")
    
    assert isinstance(embedding, list)
    assert len(embedding) == 768
    assert all(isinstance(x, float) for x in embedding)


def test_mock_provider_embed_deterministic():
    """Test that same text produces same embedding."""
    provider = MockProvider(embedding_dim=768)
    
    emb1 = provider.embed("Hello, world!")
    emb2 = provider.embed("Hello, world!")
    
    assert emb1 == emb2


def test_mock_provider_embed_different_texts():
    """Test that different texts produce different embeddings."""
    provider = MockProvider(embedding_dim=768)
    
    emb1 = provider.embed("Hello, world!")
    emb2 = provider.embed("Goodbye, world!")
    
    assert emb1 != emb2


def test_mock_provider_vocab_embeddings():
    """Test vocabulary embeddings."""
    provider = MockProvider(embedding_dim=768, vocab_size=100)
    
    vocab_emb = provider.get_vocab_embeddings()
    
    assert isinstance(vocab_emb, dict)
    assert len(vocab_emb) == 100
    for token, emb in vocab_emb.items():
        assert isinstance(emb, list)
        assert len(emb) == 768


def test_mock_provider_tokenizer():
    """Test tokenizer."""
    provider = MockProvider(vocab_size=1000)
    
    tokenizer = provider.get_tokenizer()
    
    assert isinstance(tokenizer, dict)
    assert len(tokenizer) == 1000
    assert 0 in tokenizer
    assert 999 in tokenizer


if __name__ == "__main__":
    test_mock_provider_initialization()
    test_mock_provider_embed()
    test_mock_provider_embed_deterministic()
    test_mock_provider_embed_different_texts()
    test_mock_provider_vocab_embeddings()
    test_mock_provider_tokenizer()
    print("All mock provider tests passed!")
