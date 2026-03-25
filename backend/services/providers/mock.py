"""
Mock Model Provider
Provides random embeddings for testing without requiring actual models.
"""
import random
from typing import List, Dict
from ..model_provider import ModelProvider, TokenInfo, GenerationStep


class MockProvider(ModelProvider):
    """Mock provider that generates random embeddings for testing."""

    def __init__(
        self,
        embedding_dim: int = 768,
        vocab_size: int = 50257,
    ):
        """Initialize mock provider.
        
        Args:
            embedding_dim: Dimension of embeddings to generate
            vocab_size: Size of vocabulary to simulate
        """
        super().__init__()
        self.embedding_dim = embedding_dim
        self._vocab_size = vocab_size
        self._model_loaded = True
        self._mock_vocab = {i: f"<token_{i}>" for i in range(vocab_size)}

    def load_model(self, model_path: str = "", **kwargs) -> None:
        """Mock load - no actual model needed."""
        self._model_loaded = True

    def embed(self, text: str) -> List[float]:
        """Generate random embedding for testing."""
        # Generate deterministic random embedding based on text hash
        random.seed(hash(text) % (2**32))
        return [random.gauss(0, 1) for _ in range(self.embedding_dim)]

    def get_vocab_embeddings(self) -> Dict[str, List[float]]:
        """Get random embeddings for vocabulary tokens."""
        random.seed(42)
        return {
            token: [random.gauss(0, 1) for _ in range(self.embedding_dim)]
            for token in self._mock_vocab.values()
        }

    def generate(
        self,
        prompt: str,
        max_tokens: int = 100,
        temperature: float = 0.7,
        top_k: int = 20,
    ) -> List[GenerationStep]:
        """Generate mock token sequence."""
        random.seed(hash(prompt) % (2**32))
        steps = []
        
        for i in range(max_tokens):
            token_id = random.randint(0, self._vocab_size - 1)
            top_k_tokens = [
                TokenInfo(
                    id=random.randint(0, self._vocab_size - 1),
                    text=f"<token_{random.randint(0, 100)}>",
                    logit=random.gauss(0, 1),
                    probability=random.random()
                )
                for _ in range(top_k)
            ]
            
            step = GenerationStep(
                step=i,
                token=TokenInfo(
                    id=token_id,
                    text=f"<token_{token_id}>",
                    logit=random.gauss(0, 1),
                    probability=random.random()
                ),
                top_k_tokens=top_k_tokens,
                embedding=self.embed(""),
            )
            steps.append(step)
        
        return steps

    def get_tokenizer(self) -> Dict[int, str]:
        """Get mock tokenizer."""
        return self._mock_vocab

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    @property
    def model_name(self) -> str:
        return "mock:random-embeddings"


__all__ = ["MockProvider"]
