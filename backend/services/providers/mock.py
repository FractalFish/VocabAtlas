"""
Mock Model Provider
Provides random embeddings for testing without requiring actual models.

Thread-safe: Uses random.Random instances instead of global random state.
"""
import random
from typing import List, Dict, Optional, Callable
from ..model_provider import ModelProvider, TokenInfo, GenerationStep, ModelInfo, ModelMeta


class MockProvider(ModelProvider):
    """Mock provider that generates random embeddings for testing.
    
    Thread-safe: Each method uses its own Random instance seeded deterministically.
    """

    PROVIDER_LABEL = "Mock (Testing)"
    MOCK_STORAGE_BYTES = 117_000_000 * 4
    SUPPORTED_EMBEDDING_SPACES = ['input_embeddings']

    @classmethod
    def model_meta(cls, model_id: str) -> ModelMeta:
        return ModelMeta(
            model_id=model_id,
            provider="mock",
            vocab_size=50257,
            architecture="MockCausalLM",
            hidden_size=768,
            num_parameters=117_000_000,
            used_storage=cls.MOCK_STORAGE_BYTES,
            max_position_embeddings=1024,
            gated=False,
            compatible=True,
            compat_warnings=[],
        )

    @classmethod
    def list_models(cls, offset: int = 0, limit: int = 20, search: str = None) -> List[ModelInfo]:
        """Mock provider has one option - generate random embeddings."""
        return [
            ModelInfo(
                value="mock",
                label="Mock",
                description="Random embeddings for testing",
                used_storage=cls.MOCK_STORAGE_BYTES,
                num_parameters=117_000_000,
            ),
        ]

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
        """Generate random embedding for testing.
        
        Thread-safe: Uses local Random instance.
        """
        # Generate deterministic random embedding based on text hash
        rng = random.Random(hash(text) % (2**32))
        return [rng.gauss(0, 1) for _ in range(self.embedding_dim)]

    def get_vocab_embeddings(
        self,
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ) -> Dict[str, List[float]]:
        """Get random embeddings for vocabulary tokens.
        
        Thread-safe: Uses local Random instance.
        
        Args:
            progress_callback: Optional callback(processed, total) for progress reporting.
        """
        rng = random.Random(42)
        total = len(self._mock_vocab)
        
        if progress_callback:
            progress_callback(0, total)
        
        embeddings = {}
        for i, token in enumerate(self._mock_vocab.values()):
            embeddings[token] = [rng.gauss(0, 1) for _ in range(self.embedding_dim)]
            if progress_callback and (i + 1) % 1000 == 0:
                progress_callback(i + 1, total)
        
        if progress_callback:
            progress_callback(total, total)
        
        return embeddings

    def generate(
        self,
        prompt: str,
        max_tokens: int = 100,
        temperature: float = 0.7,
        top_k: int = 20,
        top_p: float = 0.9,
        stop_sequences: Optional[list[str]] = None,
        repetition_window: Optional[int] = None,
        embedding_space: Optional[str] = None,
    ) -> List[GenerationStep]:
        """Generate mock token sequence.
        
        Thread-safe: Uses local Random instance.
        """
        rng = random.Random(hash(prompt) % (2**32))
        steps = []
        
        for i in range(max_tokens):
            token_id = rng.randint(0, self._vocab_size - 1)
            top_k_tokens = [
                TokenInfo(
                    id=rng.randint(0, self._vocab_size - 1),
                    text=f"<token_{rng.randint(0, 100)}>",
                    logit=rng.gauss(0, 1),
                    probability=rng.random()
                )
                for _ in range(top_k)
            ]
            
            step = GenerationStep(
                step=i,
                token=TokenInfo(
                    id=token_id,
                    text=f"<token_{token_id}>",
                    logit=rng.gauss(0, 1),
                    probability=rng.random()
                ),
                top_k_tokens=top_k_tokens,
                embedding=self._embed_with_rng(rng),
            )
            steps.append(step)
        
        return steps

    def _embed_with_rng(self, rng: random.Random) -> List[float]:
        """Generate embedding using provided RNG for thread safety."""
        return [rng.gauss(0, 1) for _ in range(self.embedding_dim)]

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
