"""
Sentence Transformers Provider
Lightweight embedding provider using sentence-transformers library.
Designed specifically for generating text embeddings efficiently.
"""
from functools import lru_cache
from typing import List, Optional, Callable
from ..model_provider import ModelProvider, TokenInfo, GenerationStep, ModelInfo, ModelMeta, get_default_device


def _import_sentence_transformers():
    """Lazy import of sentence-transformers."""
    try:
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer
    except ImportError:
        raise ImportError(
            "sentence-transformers not installed. Install with: pip install sentence-transformers"
        )


@lru_cache(maxsize=256)
def _fetch_st_meta(model_id: str) -> Optional[ModelMeta]:
    """Fetch sentence-transformer model metadata via HF Hub config.json."""
    import json
    try:
        from huggingface_hub import HfApi, hf_hub_download
        used_storage = None
        num_params = None
        try:
            info = HfApi().model_info(model_id)
            if info.safetensors:
                num_params = info.safetensors.total
            try:
                info_expanded = HfApi().model_info(model_id, expand=["usedStorage"])
                used_storage = getattr(info_expanded, "used_storage", None)
            except Exception:
                pass
        except Exception:
            pass

        config_path = hf_hub_download(repo_id=model_id, filename="config.json")
        with open(config_path) as f:
            config = json.load(f)
        return ModelMeta(
            model_id=model_id,
            provider="sentence-transformers",
            vocab_size=config.get("vocab_size"),
            architecture=(config.get("architectures") or [None])[0],
            hidden_size=config.get("hidden_size"),
            num_parameters=num_params or config.get("num_parameters") or config.get("n_params"),
            used_storage=used_storage,
            max_position_embeddings=config.get("max_position_embeddings"),
            gated=False,
            compatible=True,
            compat_warnings=["Generation not supported — embedding and vocabulary visualization only"],
        )
    except Exception:
        return None


class SentenceTransformerProvider(ModelProvider):
    """Model provider using Sentence Transformers for efficient embeddings."""

    PROVIDER_LABEL = "Sentence Transformers"

    @classmethod
    def model_meta(cls, model_id: str) -> Optional[ModelMeta]:
        return _fetch_st_meta(model_id)

    @classmethod
    def list_models(cls, offset: int = 0, limit: int = 20, search: str = None) -> List[ModelInfo]:
        """Return list of available models - dynamically fetched from HuggingFace Hub.
        
        Args:
            offset: Number of models to skip (for pagination)
            limit: Maximum number of models to return
            search: Optional search query to filter models
        """
        from huggingface_hub import HfApi
        api = HfApi()
        
        fetch_limit = min(max(limit * 2, 100), 200)
        
        # Build search query - always search sentence-transformers
        search_query = "sentence-transformers"
        if search:
            search_query = f"sentence-transformers {search}"
        
        # Get sentence-transformers models
        models = api.list_models(
            search=search_query,
            sort="downloads",
            limit=fetch_limit,
        )
        
        # Apply offset and limit after fetching
        filtered = []
        for model in models:
            parts = []
            if model.downloads:
                dl = f"{model.downloads // 1000}k" if model.downloads >= 1000 else str(model.downloads)
                parts.append(f"↓{dl}")
            if model.likes:
                parts.append(f"♥{model.likes}")
            description = " • ".join(parts) if parts else model.id.replace("sentence-transformers/", "")
            filtered.append(ModelInfo(
                value=model.id,
                label=model.id.replace("sentence-transformers/", ""),
                description=description,
                downloads=model.downloads or None,
                likes=model.likes or None,
                used_storage=getattr(model, "used_storage", None),
                num_parameters=None,  # Not available in list API — see /api/model-info
            ))

        return filtered[offset:offset + limit]

    def __init__(
        self,
        model_name: str = None,
        model_path: str = None,  # alias accepted from registry
        device: str = None,
    ):
        """Initialize Sentence Transformer provider."""
        super().__init__()
        self._model_id = model_name or model_path  # accept either kwarg
        self.device = device or get_default_device()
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
