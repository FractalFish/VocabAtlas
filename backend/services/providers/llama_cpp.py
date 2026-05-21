"""
Llama.cpp Model Provider
Implementation using llama-cpp-python bindings.
"""
import math
import os
from functools import lru_cache
from typing import Any, List, Dict, Optional, Callable
from ..model_provider import ModelProvider, TokenInfo, GenerationStep, ModelInfo, ModelMeta


@lru_cache(maxsize=64)
def _fetch_llama_meta(model_id: str) -> Optional[ModelMeta]:
    """Read GGUF header metadata without loading model weights."""
    if not os.path.isfile(model_id):
        return None

    meta = ModelMeta(
        model_id=model_id,
        provider="llama-cpp",
        compatible=False,
        compat_warnings=["llama.cpp does not support get_vocab_embeddings() — vocabulary cloud unavailable"],
    )

    try:
        from gguf import GGUFReader  # type: ignore[reportMissingImports]
        reader = GGUFReader(model_id)
        fields = reader.fields

        def _int(key: str) -> Optional[int]:
            f = fields.get(key)
            return int(f.parts[-1]) if f is not None else None

        def _str(key: str) -> Optional[str]:
            f = fields.get(key)
            if f is None:
                return None
            try:
                return bytes(f.parts[-1]).decode("utf-8")
            except Exception:
                return None

        meta.vocab_size = _int("llama.vocab_size") or _int("tokenizer.ggml.tokens")
        meta.hidden_size = _int("llama.embedding_length")
        meta.max_position_embeddings = _int("llama.context_length")
        meta.architecture = _str("general.architecture")
        meta.used_storage = os.path.getsize(model_id)
    except Exception:
        pass

    return meta


class LlamaCppProvider(ModelProvider):
    """Model provider using llama-cpp-python."""

    PROVIDER_LABEL = "llama.cpp (Local GGUF)"
    SUPPORTED_EMBEDDING_SPACES = ['input_embeddings']

    @classmethod
    def model_meta(cls, model_id: str) -> Optional[ModelMeta]:
        return _fetch_llama_meta(model_id)

    @classmethod
    def list_models(cls, offset: int = 0, limit: int = 20, search: str = None) -> List[ModelInfo]:
        """List available GGUF files from configured model directory."""
        import os
        model_dir = os.environ.get("LLAMA_MODEL_DIR", "/models")

        def _get_storage_size(file_path: str) -> Optional[int]:
            try:
                return os.path.getsize(file_path)
            except OSError:
                return None
        
        all_models = []
        if os.path.isdir(model_dir):
            for filename in os.listdir(model_dir):
                if not filename.endswith(".gguf"):
                    continue

                model_path = os.path.join(model_dir, filename)
                all_models.append(
                    ModelInfo(
                        value=model_path,
                        label=filename,
                        description=filename,
                        used_storage=_get_storage_size(model_path),
                        num_parameters=None,  # Requires GGUF header parse — see /api/model-info
                    )
                )
        
        if not all_models:
            return [
                ModelInfo(value="", label="No models found", description=f"Set LLAMA_MODEL_DIR or place .gguf files in {model_dir}"),
            ]
        
        # Apply search filter if provided
        if search:
            all_models = [m for m in all_models if search.lower() in m.label.lower()]
        
        # Apply pagination
        return all_models[offset:offset + limit]

    def __init__(
        self,
        model_path: str = None,
        n_ctx: int = 2048,
        n_threads: int = 4,
        n_gpu_layers: int = 0,
        verbose: bool = False,
    ):
        """Initialize llama.cpp provider.
        
        Args:
            model_path: Path to GGUF model file (required)
            n_ctx: Context window size
            n_threads: CPU threads to use
            n_gpu_layers: Number of layers to offload to GPU
            verbose: Enable verbose logging
        """
        super().__init__()
        self.model_path = model_path
        self.n_ctx = n_ctx
        self.n_threads = n_threads
        self.n_gpu_layers = n_gpu_layers

    def load_model(self, model_path: str, **kwargs) -> None:
        """Load the llama.cpp model."""
        try:
            from llama_cpp import Llama  # type: ignore[reportMissingImports, reportAttributeAccessIssue]
        except ImportError:
            raise ImportError(
                "llama-cpp-python not installed. "
                "Install with: pip install llama-cpp-python"
            )

        self._model = Llama(
            model_path=model_path,
            n_ctx=kwargs.get("n_ctx", self.n_ctx),
            n_threads=kwargs.get("n_threads", self.n_threads),
            n_gpu_layers=kwargs.get("n_gpu_layers", self.n_gpu_layers),
            verbose=kwargs.get("verbose", False),
        )
        
        # Build tokenizer mapping
        self._tokenizer = {i: self._model.tokenizer().decode([i]) for i in range(self._model.n_tokens())}
        self._model_loaded = True

    @property
    def vocab_size(self) -> int:
        if self._model is None:
            raise RuntimeError("Model not loaded")
        return self._model.n_tokens()

    @property
    def model_name(self) -> str:
        return f"llama-cpp:{self.model_path.split('/')[-1]}"

    def get_tokenizer(self):
        """Get tokenizer mapping."""
        if self._tokenizer is None:
            raise RuntimeError("Model not loaded")
        return self._tokenizer

    def embed(self, text: str) -> List[float]:
        """Generate embedding for input text using last hidden states.
        
        Note: llama-cpp-python requires specific build with embedding support.
        This uses the model's internal representations.
        """
        if self._model is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        try:
            # Use create_embedding API if available
            embedding = self._model.create_embedding(text)
            return embedding["embedding"]
        except (KeyError, AttributeError, TypeError) as e:
            # Fallback: token average as simple embedding
            # KeyError: embedding key missing from response
            # AttributeError: create_embedding not available
            # TypeError: unexpected response format
            # In production, use proper embedding model
            import logging
            logging.debug("create_embedding failed (%s), using token fallback", type(e).__name__)
            tokens = self._model.tokenize(text.encode())
            # Return simple hash-based embedding as placeholder
            # Real implementation would use model hidden states
            return [float(t) / len(tokens) for t in tokens[:128]] + [0.0] * (128 - len(tokens))

    def get_vocab_embeddings(
        self,
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ) -> Dict[str, List[float]]:
        """Get embeddings for all tokens.

        llama-cpp-python does not expose token-level embeddings directly in a
        stable, model-agnostic way. Producing vocabulary embeddings would
        require access to internal forward-pass activations or a separate
        embedding model, which is outside the current llama-cpp-python API
        surface used here.
        
        Args:
            progress_callback: Ignored (not applicable).
        
        Raises:
            NotImplementedError: Vocabulary embeddings are not available via
                llama-cpp-python in this provider.
        """
        if self._model is None:
            raise RuntimeError("Model not loaded")

        raise NotImplementedError(
            "Vocabulary embeddings not available in llama-cpp-python. Use an embedding model like sentence-transformers for token-level embeddings."
        )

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
        """Generate text and return trajectory with Top-p/k hybrid candidates.

        Probability flow (scientifically correct):
        1. Use llama.cpp logprobs (already log-probabilities from the model)
        2. Convert to probabilities via exp() for display
        3. Calculate entropy on full distribution when available
        4. Store ORIGINAL probabilities, not re-normalized ones
        5. Apply top-p filtering then cap at top-k for candidate selection
        """
        if self._model is None:
            raise RuntimeError("Model not loaded")

        steps = []
        
        # Use llama.cpp's generation with logits/logprobs output when possible.
        # The provider keeps the output shape stable even when logits are absent.
        generation_kwargs = dict(
            max_tokens=max_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            echo=False,
            stream=False,
            logprobs=top_k,  # Request top-k logprobs per token
        )
        try:
            output = self._model(prompt, **generation_kwargs)
        except TypeError:
            # Older bindings may not accept top_p in the direct call signature.
            generation_kwargs.pop("top_p", None)
            output = self._model(prompt, **generation_kwargs)
        
        # Extract tokens and build trajectory
        choice = output["choices"][0]
        tokens = choice.get("logprobs", {}).get("tokens", [])
        logprobs = choice.get("logprobs")
        
        for i, token_text in enumerate(tokens):
            # Get the actual token ID by looking up the token text
            token_id = self._get_token_id(token_text)
            
            # Use per-step logprobs when available; otherwise keep placeholders.
            top_k_tokens, entropy = self._get_top_p_k_tokens_with_entropy(logprobs, i, top_k, top_p)
            token_logit, token_probability = self._get_step_token_scores(logprobs, i)
            
            step = GenerationStep(
                step=i,
                token=TokenInfo(
                    id=token_id,  # Use actual token ID, not step index
                    text=token_text,
                    logit=token_logit,
                    probability=token_probability,
                ),
                top_k_tokens=top_k_tokens,
                embedding=None,
                entropy=entropy,  # Shannon entropy of candidate distribution
            )
            steps.append(step)
        
        return steps
    
    def _get_token_id(self, token_text: str) -> int:
        """Get token ID from token text using the tokenizer mapping."""
        if self._tokenizer is None:
            return 0
        
        # Reverse lookup: find token ID from text
        for token_id, text in self._tokenizer.items():
            if text == token_text:
                return token_id
        
        # Fallback: try to tokenize the text directly
        if self._model is not None:
            try:
                tokens = self._model.tokenize(token_text.encode(), add_bos=False)
                if tokens:
                    return tokens[0]
            except Exception:
                pass
        
        return 0  # Fallback to 0 if not found

    def _get_top_k_logits(self, k: int) -> List[TokenInfo]:
        """Get top-k tokens with their logits.

        Returns placeholder token data only. Real logits are not exposed by the
        current llama-cpp-python usage in this provider.
        """
        # Placeholder implementation
        import logging

        logging.warning("Using placeholder logits - production implementation pending")
        return [
            TokenInfo(
                id=i,
                text=f"<token_{i}>",
                logit=0.0,
                probability=0.0
            )
            for i in range(k)
        ]

    def _get_step_token_scores(
        self,
        logprobs: Optional[Dict[str, Any]],
        step_index: int,
    ) -> tuple[float, float]:
        """Extract chosen-token scores for a decode step if available."""
        if not isinstance(logprobs, dict):
            return 0.0, 0.0

        token_logprobs = logprobs.get("token_logprobs")
        if isinstance(token_logprobs, list) and step_index < len(token_logprobs):
            token_logprob = token_logprobs[step_index]
            if token_logprob is not None:
                probability = math.exp(float(token_logprob))
                return float(token_logprob), probability

        return 0.0, 0.0

    def _get_top_p_k_tokens_with_entropy(
        self,
        logprobs: Optional[Dict[str, Any]],
        step_index: int,
        top_k: int,
        top_p: float,
    ) -> tuple[List[TokenInfo], Optional[float]]:
        """Return top-p tokens capped by top-k for a decode step, with entropy.

        When llama.cpp provides per-step candidate logprobs:
        1. Convert logprobs to probabilities (these are ORIGINAL probs from model)
        2. Calculate entropy on the candidate distribution
        3. Apply nucleus filtering (top_p) then cap at top_k
        4. Store ORIGINAL probabilities (not re-normalized)
        
        Returns:
            Tuple of (top_k_tokens, entropy)
        """
        if not isinstance(logprobs, dict):
            return self._get_top_k_logits(top_k), None

        top_logprobs = logprobs.get("top_logprobs")
        if not isinstance(top_logprobs, list) or step_index >= len(top_logprobs):
            return self._get_top_k_logits(top_k), None

        step_candidates = top_logprobs[step_index]
        if not isinstance(step_candidates, dict) or not step_candidates:
            return self._get_top_k_logits(top_k), None

        candidates: List[TokenInfo] = []
        for token_text, token_logprob in step_candidates.items():
            if token_logprob is None:
                continue
            # Convert log-probability to probability
            probability = math.exp(float(token_logprob))
            # Get actual token ID from tokenizer
            token_id = self._get_token_id(str(token_text))
            candidates.append(
                TokenInfo(
                    id=token_id,  # Use actual token ID, not sequential index
                    text=str(token_text),
                    logit=float(token_logprob),
                    probability=probability,  # Original probability from model
                )
            )

        if not candidates:
            return self._get_top_k_logits(top_k), None

        # Calculate entropy on the candidate distribution (before filtering)
        # H = -sum(p * log(p)) for p > 0
        entropy = 0.0
        for candidate in candidates:
            p = candidate.probability
            if p > 0:
                entropy -= p * math.log(p)

        # Sort by probability descending
        candidates.sort(key=lambda item: item.probability, reverse=True)

        # Apply nucleus filtering (top_p) - filter but keep ORIGINAL probabilities
        if top_p < 1.0:
            filtered: List[TokenInfo] = []
            cumulative_probability = 0.0
            for candidate in candidates:
                filtered.append(candidate)
                cumulative_probability += candidate.probability
                if cumulative_probability >= top_p:
                    break
            candidates = filtered or candidates[:1]

        # Cap at top_k (keep original probabilities)
        result = candidates[: max(top_k, 1)]
        if result:
            return result, entropy
        else:
            return self._get_top_k_logits(top_k), None


__all__ = ["LlamaCppProvider"]
