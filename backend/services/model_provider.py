"""
Model Provider Abstract Interface
Defines the contract for all LLM backends (llama.cpp, Hugging Face, etc.)
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Callable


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
    embedding_space: str = "input_embedding"  # "input_embedding" or "last_hidden_state"


@dataclass
class ModelInfo:
    """Information about an available model."""
    value: str
    label: str
    description: str
    downloads: Optional[int] = None
    likes: Optional[int] = None
    used_storage: Optional[int] = None
    num_parameters: Optional[int] = None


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

    def unload(self) -> None:
        """Release model weights and free GPU memory.

        Deletes the model and tokenizer references, runs garbage collection,
        and empties the CUDA cache when a GPU is available.
        Subclasses may override to add provider-specific cleanup.
        """
        import gc

        self._model = None
        self._tokenizer = None
        self._model_loaded = False
        gc.collect()

        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
        except ImportError:
            pass

    @abstractmethod
    def embed(self, text: str) -> List[float]:
        """Generate embedding for input text."""
        pass

    @abstractmethod
    def get_vocab_embeddings(
        self,
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ) -> Dict[str, List[float]]:
        """Get embeddings for all tokens in the vocabulary.
        
        Args:
            progress_callback: Optional callback(processed, total) for progress reporting.
        """
        pass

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
        embedding_space: Optional[str] = None,
    ) -> List[GenerationStep]:
        """Generate text and return trajectory with top-k logits at each step.

        Uses a Top-p/k hybrid sampling approach for nucleus-aware generation.

        Embedding contract
        ------------------
        Each returned GenerationStep MUST populate `embedding` and `embedding_space`
        with the richest representation the provider can produce at that step:

        - "input_embedding"  (default): the static token embedding matrix row for the
          generated token. All providers that expose an embedding matrix can do this.
          The routing layer uses an exact token_id → vocabulary-index lookup, so no
          UMAP approximation is introduced.

        - "last_hidden_state": the contextual last hidden state of the generated token
          computed over the full generation context (not a static matrix lookup).
          Only providers with access to transformer hidden states should set this.
          The routing layer will project these via transform() into the vocabulary
          UMAP space when the vocabulary was also fitted on last_hidden_states.

        Providers MUST NOT set embedding_space to a value they do not actually extract;
        the routing layer trusts this tag to decide which code path to take.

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
__all__ = ["ModelProvider", "ModelMeta", "TokenInfo", "GenerationStep"]
