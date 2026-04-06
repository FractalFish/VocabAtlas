"""
Sentence Transformers Provider
Lightweight embedding provider using sentence-transformers library.
Designed specifically for generating text embeddings efficiently.
"""
from typing import List, Optional, Callable
from ..model_provider import ModelProvider, TokenInfo, GenerationStep


def _import_sentence_transformers():
    """Lazy import of sentence-transformers."""
    try:
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer
    except ImportError:
        raise ImportError(
            "sentence-transformers not installed. Install with: pip install sentence-transformers"
        )


class SentenceTransformerProvider(ModelProvider):
    """Model provider using Sentence Transformers for efficient embeddings."""

    DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: str = "cpu",
    ):
        """Initialize Sentence Transformer provider.
        
        Args:
            model_name: Model identifier (e.g., 'sentence-transformers/all-MiniLM-L6-v2', 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')
            device: Device to run on ('cuda' or 'cpu')
        """
        super().__init__()
        self._model_id = model_name
        self.device = device
        self._model = None

    def load_model(self, model_path: str = None, **kwargs) -> None:
        """Load the sentence transformer model."""
        SentenceTransformer = _import_sentence_transformers()
        
        # Use provided model_path as model_name if different from default
        model_to_load = model_path if model_path else self._model_id
        # Keep internal model identifier in sync with the loaded model
        self._model_id = model_to_load
        
        self._model = SentenceTransformer(
            model_to_load,
            device=self.device,
            cache_folder=kwargs.get("cache_folder", None),
        )
        self._model_loaded = True

    @property
    def vocab_size(self) -> int:
        """Sentence transformers don't have vocab in the traditional sense."""
        return 0

    @property
    def model_name(self) -> str:
        return f"st:{self._model_id}"

    def embed(self, text: str) -> List[float]:
        """Generate embedding for input text."""
        if self._model is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        embedding = self._model.encode(text, convert_to_numpy=True)
        return embedding.tolist()

    def get_vocab_embeddings(
        self,
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ) -> dict:
        """Not applicable for sentence transformers.
        
        Args:
            progress_callback: Ignored (no vocab to iterate).
        """
        return {}

    def get_tokenizer(self) -> dict:
        """Sentence transformers don't expose a discrete vocabulary tokenizer."""
        return {}

    def generate(self, prompt: str, **kwargs) -> List[GenerationStep]:
        """Not supported for sentence transformers."""
        raise NotImplementedError(
            "Text generation is not supported by SentenceTransformerProvider. "
            "Use HuggingFaceProvider or LlamaCppProvider for generation."
        )


__all__ = ["SentenceTransformerProvider"]
