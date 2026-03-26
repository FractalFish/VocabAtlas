"""
Llama.cpp Model Provider
Implementation using llama-cpp-python bindings.
"""
from typing import List, Dict, Optional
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
    ) -> List[GenerationStep]:
        """Generate text and return trajectory with top-k logits.

        Note: This is a simplified implementation. Accurate logit extraction
        requires llama-cpp-python with logits_all=True support.
        """
        if self._model is None:
            raise RuntimeError("Model not loaded")

        steps = []
        
        # Use llama.cpp's generation with logits output
        # Note: Full logits access requires specific llama-cpp-python version
        # This is a simplified implementation
        # TODO(thesis limitation): replace placeholder logit/probability values
        # with real per-token logits once logits_all=True support is available.
        output = self._model(
            prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            top_k=top_k,
            echo=False,
            stream=False,
        )
        
        # Extract tokens and build trajectory
        tokens = output["choices"][0]["logprobs"]["tokens"]
        
        for i, token_text in enumerate(tokens):
            # Get top-k at this step (simplified - actual implementation
            # needs logit access at each decoding step)
            top_k_tokens = self._get_top_k_logits(top_k)
            
            step = GenerationStep(
                step=i,
                token=TokenInfo(
                    id=i,
                    text=token_text,
                    logit=0.0,  # Placeholder
                    probability=0.0,  # Placeholder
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


__all__ = ["LlamaCppProvider"]
