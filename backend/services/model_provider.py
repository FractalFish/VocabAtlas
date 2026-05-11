"""
Model Provider Abstract Interface
Defines the contract for all LLM backends (llama.cpp, Hugging Face, etc.)

Embedding spaces used in this project:
- ``input_embeddings``: The token embedding lookup table (``get_input_embeddings().weight``).
  Context-independent — every occurrence of a token maps to the same vector regardless of
  surrounding tokens.  Used by :meth:`get_vocab_embeddings` to build the vocabulary UMAP.
- ``last_hidden_states``: The output of the full transformer stack for a given input.
  Context-dependent for multi-token inputs; context-independent only for single-token inputs.
  Used by :meth:`embed` (mean-pooled over sequence length) and optionally by
  :meth:`get_vocab_hidden_states` (single-token forward pass per vocabulary item).

The vocabulary UMAP is historically fitted on ``input_embeddings``.  Trajectory token
positions produced by :meth:`generate` were *also* sourced from the input embedding matrix,
so vocabulary and trajectory lived in the same space — but that space is pre-transformer
and does not capture what the model actually computes.

Switching the vocabulary UMAP (and trajectory embeddings) to ``last_hidden_states`` makes
the visualisation semantically consistent with :meth:`embed` and more representative of
the model's internal computation.  See :meth:`get_vocab_hidden_states` for the prototype.
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Callable, Literal

# Embedding space identifier shared across providers and the vocabulary UMAP service.
EmbeddingSpace = Literal["input_embeddings", "last_hidden_states"]


def get_default_device() -> str:
    """Return 'cuda' if a CUDA GPU is available, otherwise 'cpu'."""
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


@dataclass
class TokenInfo:
    """Information about a single token."""
    id: int
    text: str
    logit: float
    probability: float


@dataclass
class GenerationStep:
    """Single step in the generation process."""
    step: int
    token: TokenInfo
    top_k_tokens: List[TokenInfo]
    embedding: Optional[List[float]] = None
    entropy: Optional[float] = None  # Shannon entropy of full probability distribution (pre-filter)


@dataclass
class ModelInfo:
    """Information about an available model."""
    value: str
    label: str
    description: str
    downloads: Optional[int] = None
    likes: Optional[int] = None
    used_storage: Optional[int] = None


@dataclass
class ProviderInfo:
    """Information about a provider."""
    value: str
    label: str


@dataclass
class ModelMeta:
    """Lightweight model metadata fetched without loading weights."""
    model_id: str
    provider: str
    vocab_size: Optional[int] = None
    architecture: Optional[str] = None
    hidden_size: Optional[int] = None
    num_parameters: Optional[int] = None
    used_storage: Optional[int] = None
    max_position_embeddings: Optional[int] = None
    gated: bool = False
    compatible: bool = True
    compat_warnings: List[str] = field(default_factory=list)


class ModelProvider(ABC):
    """Abstract base class for model providers."""

    # Display label for this provider (override in subclasses)
    PROVIDER_LABEL: str = ""

    # Embedding space produced by generate() for trajectory steps.
    # HuggingFaceProvider overrides this to "last_hidden_states".
    trajectory_embedding_space: EmbeddingSpace = "input_embeddings"

    def __init__(self):
        self._model = None
        self._tokenizer = None
        self._model_loaded = False

    @classmethod
    def model_meta(cls, model_id: str) -> Optional['ModelMeta']:
        """Return lightweight metadata without loading weights. Override in subclasses."""
        return None

    @classmethod
    def get_provider_info(cls) -> ProviderInfo:
        """Return provider info for this provider."""
        return ProviderInfo(
            value="",  # overridden by registry key in list_providers_with_info
            label=cls.PROVIDER_LABEL or cls.__name__.replace("Provider", ""),
        )

    @abstractmethod
    def load_model(self, model_path: str, **kwargs) -> None:
        """Load the model from the given path."""
        pass

    def is_ready(self) -> bool:
        """Check if the model is loaded and ready."""
        # For mock provider, _model_loaded is sufficient
        return self._model_loaded and (self._model is not None or type(self).__name__ == "MockProvider")

    @abstractmethod
    def embed(self, text: str) -> List[float]:
        """Generate embedding for input text.

        Returns the **last hidden state** of the model, mean-pooled over the
        sequence length.  This is a context-dependent representation that lives
        in the *post-transformer* (``last_hidden_states``) embedding space — not
        the pre-transformer input embedding space used by :meth:`get_vocab_embeddings`.
        """
        pass

    @abstractmethod
    def get_vocab_embeddings(
        self,
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ) -> Dict[str, List[float]]:
        """Get **input embeddings** for all tokens in the vocabulary.

        Returns the raw token embedding lookup table (``get_input_embeddings().weight``),
        i.e. the vectors *before* any transformer layer.  These embeddings are
        context-independent: the same token always maps to the same vector.

        The vocabulary UMAP is fitted on these vectors by default.  To fit on the
        post-transformer representation instead, use :meth:`get_vocab_hidden_states`.

        Args:
            progress_callback: Optional callback(processed, total) for progress reporting.
        """
        pass

    def get_vocab_hidden_states(
        self,
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ) -> Dict[str, List[float]]:
        """Get **last hidden states** for vocabulary tokens via single-token forward passes.

        Computes the last hidden state for each vocabulary token by running it
        through the full model as a single-token input (no surrounding context).
        Unlike :meth:`get_vocab_embeddings`, which returns the pre-transformer
        input embedding, this method captures the post-transformer representation
        — what the model actually *uses* internally.

        Single-token inputs mean there is no cross-token attention, so the result
        is still context-independent; however, positional encoding (position 0) and
        all feed-forward / normalisation layers are applied, making the space
        semantically richer than the raw input embedding.

        Not all providers can implement this.  Providers that cannot raise
        :class:`NotImplementedError`.

        Args:
            progress_callback: Optional callback(processed, total) for progress reporting.

        Raises:
            NotImplementedError: If the provider does not support hidden-state extraction.
            RuntimeError: If the model is not loaded.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not support get_vocab_hidden_states(). "
            "Only providers that expose the full transformer forward pass implement this method."
        )

    @abstractmethod
    def generate(
        self,
        prompt: str,
        max_tokens: int = 100,
        temperature: float = 0.7,
        top_k: int = 20,
        top_p: float = 0.9,
        stop_sequences: Optional[List[str]] = None,
        repetition_window: Optional[int] = None,
    ) -> List[GenerationStep]:
        """Generate text and return trajectory with top-k logits at each step.

        Uses a Top-p/k hybrid sampling approach for nucleus-aware generation.
        
        Args:
            stop_sequences: If the generated text ends with any of these strings,
                stop generation early.
            repetition_window: If set, stop when the last N tokens form a
                repeating pattern (e.g. "the the the").
        """
        pass

    @abstractmethod
    def get_tokenizer(self) -> Dict[int, str]:
        """Get the tokenizer for this model."""
        pass

    @property
    @abstractmethod
    def vocab_size(self) -> int:
        """Return vocabulary size."""
        pass

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Return model name/identifier."""
        pass


# Export for convenience
__all__ = ["ModelProvider", "ModelMeta", "TokenInfo", "GenerationStep", "EmbeddingSpace"]
