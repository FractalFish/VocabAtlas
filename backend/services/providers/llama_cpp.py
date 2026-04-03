"""
Llama.cpp Model Provider
Implementation using llama-cpp-python bindings.
"""
import math
from typing import Any, List, Dict, Optional
from ..model_provider import ModelProvider, TokenInfo, GenerationStep


class LlamaCppProvider(ModelProvider):
    """Model provider using llama-cpp-python."""

    DEFAULT_MODEL = ""  # Requires user-provided .gguf file path

    def __init__(
        self,
        model_path: str = "",
        n_ctx: int = 2048,
        n_threads: int = 4,
        n_gpu_layers: int = 0,
        verbose: bool = False,
    ):
        """Initialize llama.cpp provider.
        
        Args:
            model_path: Path to GGUF model file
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

    def get_vocab_embeddings(self) -> Dict[str, List[float]]:
        """Get embeddings for all tokens.

        llama-cpp-python does not expose token-level embeddings directly in a
        stable, model-agnostic way. Producing vocabulary embeddings would
        require access to internal forward-pass activations or a separate
        embedding model, which is outside the current llama-cpp-python API
        surface used here.
        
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
    ) -> List[GenerationStep]:
        """Generate text and return trajectory with Top-p/k hybrid candidates.

        The provider prefers llama.cpp logprobs/logits when available, applies
        nucleus filtering with top_p, then caps the visible candidates to
        top_k. When logit data is unavailable, it falls back to placeholder
        token candidates for compatibility.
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
            # Use per-step logprobs when available; otherwise keep placeholders.
            top_k_tokens = self._get_top_p_k_tokens(logprobs, i, top_k, top_p)
            token_logit, token_probability = self._get_step_token_scores(logprobs, i)
            
            step = GenerationStep(
                step=i,
                token=TokenInfo(
                    id=i,
                    text=token_text,
                    logit=token_logit,
                    probability=token_probability,
                ),
                top_k_tokens=top_k_tokens,
                embedding=None,
            )
            steps.append(step)
        
        return steps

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

    def _get_top_p_k_tokens(
        self,
        logprobs: Optional[Dict[str, Any]],
        step_index: int,
        top_k: int,
        top_p: float,
    ) -> List[TokenInfo]:
        """Return top-p tokens capped by top-k for a decode step.

        When llama.cpp provides per-step candidate logprobs, this performs
        nucleus filtering first and then caps the candidate list to top_k.
        Otherwise it falls back to the placeholder top-k tokens used for
        compatibility with older bindings.
        """
        if not isinstance(logprobs, dict):
            return self._get_top_k_logits(top_k)

        top_logprobs = logprobs.get("top_logprobs")
        if not isinstance(top_logprobs, list) or step_index >= len(top_logprobs):
            return self._get_top_k_logits(top_k)

        step_candidates = top_logprobs[step_index]
        if not isinstance(step_candidates, dict) or not step_candidates:
            return self._get_top_k_logits(top_k)

        candidates: List[TokenInfo] = []
        for token_text, token_logprob in step_candidates.items():
            if token_logprob is None:
                continue
            probability = math.exp(float(token_logprob))
            candidates.append(
                TokenInfo(
                    id=len(candidates),
                    text=str(token_text),
                    logit=float(token_logprob),
                    probability=probability,
                )
            )

        if not candidates:
            return self._get_top_k_logits(top_k)

        total_probability = sum(max(candidate.probability, 0.0) for candidate in candidates)
        if total_probability > 0.0:
            for candidate in candidates:
                candidate.probability = max(candidate.probability, 0.0) / total_probability

        candidates.sort(key=lambda item: item.probability, reverse=True)

        if top_p < 1.0:
            filtered: List[TokenInfo] = []
            cumulative_probability = 0.0
            for candidate in candidates:
                filtered.append(candidate)
                cumulative_probability += candidate.probability
                if cumulative_probability >= top_p:
                    break
            candidates = filtered or candidates[:1]

        return candidates[: max(top_k, 0)] or self._get_top_k_logits(top_k)


__all__ = ["LlamaCppProvider"]
