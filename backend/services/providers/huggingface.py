"""
Hugging Face Model Provider
Implementation using Transformers library (GPT-2, Llama, etc.)

NOTE: Dependencies are imported lazily to allow optional installation.
Install with: pip install transformers torch
"""
from functools import lru_cache
from typing import List, Dict, Optional, Callable, TYPE_CHECKING
import os
import numpy as np

# Lazy imports - only import when actually needed
if TYPE_CHECKING:
    import torch  # type: ignore[reportMissingImports]
    from transformers import (  # type: ignore[reportMissingImports]
        AutoModelForCausalLM,
        AutoTokenizer,
        PreTrainedModel,
        PreTrainedTokenizer,
    )

from ..model_provider import ModelProvider, TokenInfo, GenerationStep, ModelInfo, ModelMeta, get_default_device


def _import_torch():
    """Lazy import of torch."""
    try:
        import torch  # type: ignore[reportMissingImports]
        return torch
    except ImportError:
        raise ImportError(
            "torch not installed. Install with: pip install torch"
        )


def _import_transformers():
    """Lazy import of transformers."""
    try:
        from transformers import (  # type: ignore[reportMissingImports]
            AutoModelForCausalLM,
            AutoTokenizer,
        )
        return AutoModelForCausalLM, AutoTokenizer
    except ImportError:
        raise ImportError(
            "transformers not installed. Install with: pip install transformers"
        )


@lru_cache(maxsize=256)
def _fetch_hf_meta(model_id: str) -> Optional[ModelMeta]:
    """Fetch HuggingFace model metadata via config.json — no weights downloaded."""
    import json
    try:
        from huggingface_hub import hf_hub_download, HfApi

        used_storage = None
        gated = False
        try:
            info = HfApi().model_info(model_id, expand=["usedStorage"])
            gated = bool(getattr(info, "gated", False))
            used_storage = getattr(info, "used_storage", None)
        except Exception:
            pass

        try:
            config_path = hf_hub_download(repo_id=model_id, filename="config.json")
            with open(config_path) as f:
                config = json.load(f)
        except Exception:
            # Config unavailable — gated without token, private repo, or network error
            compat_warnings: List[str] = []
            if gated and not os.environ.get("HF_TOKEN"):
                compat_warnings.append("Model is gated — set HF_TOKEN env var to access")
            else:
                compat_warnings.append("Model config unavailable")
            return ModelMeta(
                model_id=model_id,
                provider="huggingface",
                gated=gated,
                compatible=True,
                compat_warnings=compat_warnings,
            )

        architecture = (config.get("architectures") or [None])[0]
        compat_warnings = []
        compatible = True
        arch = architecture or ""
        if not any(lm in arch for lm in ["LMHead", "CausalLM", "ForCausalLM"]):
            compatible = False
            compat_warnings.append(
                f"Architecture '{arch or 'unknown'}' has no LM head — generate() unavailable"
            )
        if gated and not os.environ.get("HF_TOKEN"):
            compat_warnings.append("Model is gated — set HF_TOKEN env var to access")

        return ModelMeta(
            model_id=model_id,
            provider="huggingface",
            vocab_size=config.get("vocab_size"),
            architecture=architecture,
            hidden_size=config.get("hidden_size"),
            num_parameters=None,
            used_storage=used_storage,
            max_position_embeddings=config.get("max_position_embeddings"),
            gated=gated,
            compatible=compatible,
            compat_warnings=compat_warnings,
        )
    except Exception:
        return None


class HuggingFaceProvider(ModelProvider):
    """Model provider using Hugging Face Transformers."""

    PROVIDER_LABEL = "Hugging Face (Transformers)"

    @classmethod
    def model_meta(cls, model_id: str) -> Optional[ModelMeta]:
        return _fetch_hf_meta(model_id)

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
        
        # Cap at 200 — client fetches 100 at a time; over-fetch slightly to absorb filtering
        fetch_limit = min(max(limit * 2, 100), 200)

        # Restrict to text-generation so encoder-only, vision, and embedding
        # models don't appear — they can't serve generate() and would all show ⚠.
        models = api.list_models(
            pipeline_tag="text-generation",
            sort="downloads",
            limit=fetch_limit,
            search=search,
        )
        
        # Apply offset and limit after fetching
        filtered = []
        for model in models:
            # Filter out quantized/GGML models
            if any(prefix in model.id.lower() for prefix in ["ggml", "quantized", "4bit", "8bit"]):
                continue
            
            # Build useful description from available metrics
            parts = []
            if model.downloads:
                dl = f"{model.downloads // 1000}k" if model.downloads >= 1000 else str(model.downloads)
                parts.append(f"↓{dl}")
            if model.likes:
                parts.append(f"♥{model.likes}")
            
            description = " • ".join(parts) if parts else model.id
            
            filtered.append(ModelInfo(
                value=model.id,
                label=model.id.split("/")[-1] if "/" in model.id else model.id,
                description=description,
                downloads=model.downloads or None,
                likes=model.likes or None,
                used_storage=getattr(model, "used_storage", None),
            ))
        
        return filtered[offset:offset + limit]

    def __init__(
        self,
        model_path: str = None,
        device: str = None,
        dtype: str = "float32",
        token: Optional[str] = None,
    ):
        """Initialize Hugging Face provider.
        
        Args:
            model_path: Model identifier (required)
            device: Device to run on ('cuda' or 'cpu')
            dtype: Data type ('float32', 'float16', 'bfloat16')
            token: HuggingFace token for authenticated requests
        """
        super().__init__()
        self.model_path = model_path
        self.device = device or get_default_device()
        self.dtype_name = dtype
        self._token = token or os.environ.get("HF_TOKEN")
        self._embedding_matrix = None

    def load_model(self, model_path: str, **kwargs) -> None:
        """Load the Hugging Face model and tokenizer."""
        torch = _import_torch()
        AutoModelForCausalLM, AutoTokenizer = _import_transformers()

        # Keep model identifier in sync with the loaded model.
        self.model_path = model_path
        
        self.dtype = getattr(torch, self.dtype_name)
        
        # Default to CPU explicitly - large models (7B+) need more memory than containers provide
        # Users with GPU can override via device argument
        requested_device = kwargs.get("device", self.device)
        if requested_device == "cuda" or requested_device is None:
            if torch.cuda.is_available():
                self.device = "cuda"
            else:
                self.device = "cpu"
        else:
            self.device = requested_device
        
        self._tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            token=self._token,
            trust_remote_code=kwargs.get("trust_remote_code", True),
        )

        # Set padding token if not set
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token

        # For large models (>7B params), use device_map="auto" to offload layers to CPU/disk
        # This prevents OOM in memory-constrained containers
        kwargs.setdefault("low_cpu_mem_usage", True)
        
        # Load model with appropriate device mapping
        if self.device == "cuda":
            # Try to distribute across GPU+CPU if model is large
            self._model = AutoModelForCausalLM.from_pretrained(
                model_path,
                token=self._token,
                dtype=self.dtype,
                device_map="auto",  # Auto-offload for large models
                trust_remote_code=kwargs.get("trust_remote_code", True),
                low_cpu_mem_usage=True,
            )
        else:
            # CPU-only for containers with limited memory
            self._model = AutoModelForCausalLM.from_pretrained(
                model_path,
                token=self._token,
                dtype=self.dtype,
                device_map=self.device,
                trust_remote_code=kwargs.get("trust_remote_code", True),
                low_cpu_mem_usage=True,
            )
        self._model.eval()

        # Cache embedding matrix for vocab access
        if hasattr(self._model, "get_input_embeddings"):
            self._embedding_matrix = self._model.get_input_embeddings().weight.detach()
        
        self._model_loaded = True

    @property
    def vocab_size(self) -> int:
        if self._tokenizer is None:
            raise RuntimeError("Model not loaded")
        return len(self._tokenizer)

    @property
    def model_name(self) -> str:
        return f"hf:{self.model_path}"

    def get_tokenizer(self):
        """Get the tokenizer."""
        if self._tokenizer is None:
            raise RuntimeError("Model not loaded")
        return self._tokenizer

    def embed(self, text: str) -> List[float]:
        """Generate embedding for input text using mean pooling of last hidden state.

        This method operates in the **last_hidden_states** embedding space: the input
        is tokenised, passed through the full transformer stack, and the last hidden
        state is mean-pooled over the sequence length.  The result is a contextual,
        post-transformer representation.

        Note: This space is *different* from the input embedding space used by
        :meth:`get_vocab_embeddings`.  When vocabulary UMAP is fitted on input
        embeddings, projecting the output of this method via ``transform()`` is
        semantically inconsistent.  Use :meth:`get_vocab_hidden_states` to fit the
        vocabulary UMAP in the same space as this method.
        """
        if self._model is None or self._tokenizer is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        torch = _import_torch()
        
        # Encode text
        inputs = self._tokenizer(text, return_tensors="pt", padding=True, truncation=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self._model(**inputs, output_hidden_states=True)
            # Use last hidden state
            hidden_states = outputs.hidden_states[-1]
            
            # Mean pooling over sequence length
            attention_mask = inputs["attention_mask"]
            mask_expanded = attention_mask.unsqueeze(-1).expand(hidden_states.size()).float()
            sum_embeddings = torch.sum(hidden_states * mask_expanded, dim=1)
            sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
            embedding = (sum_embeddings / sum_mask).squeeze().cpu().numpy().tolist()
        
        return embedding

    def get_vocab_embeddings(
        self,
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ) -> Dict[str, List[float]]:
        """Get **input embeddings** for all vocabulary tokens.

        Returns vectors from the token embedding lookup table
        (``model.get_input_embeddings().weight``).  These are the token representations
        *before* any transformer layer — context-independent and computationally cheap
        (a single matrix lookup per token).

        This is the default source for fitting the vocabulary UMAP.  The resulting
        UMAP captures token *similarity in input space*, not the richer structure
        computed by the transformer.  To fit the UMAP on post-transformer
        representations instead, use :meth:`get_vocab_hidden_states`.

        For memory efficiency with large vocabularies (100K+ tokens), this method
        delegates to :meth:`get_vocab_embeddings_numpy` and converts the result to
        the legacy dict format.

        Args:
            progress_callback: Optional callback(processed, total) for progress reporting.
        """
        token_texts, token_ids, embeddings_np = self.get_vocab_embeddings_numpy(progress_callback)
        # Convert to legacy dict format for backward compatibility
        return {text: embeddings_np[i].tolist() for i, text in enumerate(token_texts)}

    def get_vocab_embeddings_numpy(
        self,
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ) -> tuple:
        """Get **input embeddings** for all vocabulary tokens as numpy arrays (memory-efficient).

        Returns:
            Tuple of (token_texts: list[str], token_ids: list[int], embeddings: np.ndarray)
            where embeddings has shape (vocab_size, embedding_dim) in float32.

        Args:
            progress_callback: Optional callback(processed, total) for progress reporting.
        """
        if self._model is None or self._tokenizer is None:
            raise RuntimeError("Model not loaded")

        torch = _import_torch()
        
        vocab = self._tokenizer.get_vocab()
        total = len(vocab)
        
        # Report initial progress
        if progress_callback:
            progress_callback(0, total)

        token_texts = []
        token_ids = []
        
        with torch.no_grad():
            if self._embedding_matrix is not None:
                # Collect all token texts and IDs
                for token_str, token_id in vocab.items():
                    token_texts.append(token_str)
                    token_ids.append(token_id)
                
                # Pre-allocate numpy array to avoid massive intermediate GPU tensors
                embedding_dim = self._embedding_matrix.shape[1]
                embeddings_np = np.zeros((total, embedding_dim), dtype=np.float32)
                
                # Process in batches to balance GPU memory and throughput
                batch_size = 10000
                for i in range(0, total, batch_size):
                    batch_end = min(i + batch_size, total)
                    batch_ids = token_ids[i:batch_end]
                    
                    # Create tensor on same device as embedding_matrix
                    tensor_ids = torch.tensor(batch_ids, dtype=torch.long, device=self._embedding_matrix.device)
                    batch_embeddings = self._embedding_matrix[tensor_ids].cpu().numpy().astype(np.float32)
                    embeddings_np[i:batch_end] = batch_embeddings
                    
                    if progress_callback:
                        progress_callback(batch_end, total)
            else:
                # No embedding matrix available — return empty embeddings
                embeddings_np = np.zeros((total, 0), dtype=np.float32)
                for token_str, token_id in vocab.items():
                    token_texts.append(token_str)
                    token_ids.append(token_id)
                if progress_callback:
                    progress_callback(total, total)

        return token_texts, token_ids, embeddings_np

    def get_vocab_hidden_states(
        self,
        progress_callback: Optional[Callable[[int, int], None]] = None,
        batch_size: int = 256,
    ) -> Dict[str, List[float]]:
        """Get **last hidden states** for all vocabulary tokens.

        Computes the last hidden state for each vocabulary token by running it
        through the full model as a single-token input (``seq_len=1``).  Because
        each token is processed without surrounding context, there is no
        cross-token attention; however, positional encoding (position 0) and all
        feed-forward, layer-norm, and attention layers are applied.

        This produces an embedding for each token in the **last_hidden_states**
        space — the same space used by :meth:`embed` — making it suitable for
        fitting a vocabulary UMAP that is consistent with trajectory embeddings
        produced by :meth:`generate`.

        Compared to :meth:`get_vocab_embeddings`:

        - *Richer*: captures what the model computes, not just the lookup table.
        - *Slower*: requires ``ceil(vocab_size / batch_size)`` forward passes.
        - *Consistent* with :meth:`embed` and with the trajectory embeddings in
          :meth:`generate` (which also use the last hidden state of the generated
          token in its context).

        Args:
            progress_callback: Optional callback(processed, total) for progress reporting.
            batch_size: Number of single-token inputs per forward pass (default: 256).
                Reduce if you encounter out-of-memory errors on large models.

        Returns:
            Dict mapping token text to last hidden state vector
            (shape ``[hidden_size]``).

        Raises:
            RuntimeError: If the model is not loaded.
        """
        if self._model is None or self._tokenizer is None:
            raise RuntimeError("Model not loaded")

        torch = _import_torch()

        vocab = self._tokenizer.get_vocab()
        total = len(vocab)
        hidden_states_dict: Dict[str, List[float]] = {}

        if progress_callback:
            progress_callback(0, total)

        items = list(vocab.items())
        with torch.no_grad():
            for batch_start in range(0, total, batch_size):
                batch_end = min(batch_start + batch_size, total)
                batch = items[batch_start:batch_end]

                # Build (batch_size, 1) input tensor — each row is one vocabulary token
                token_ids = [token_id for _, token_id in batch]
                input_ids = torch.tensor(
                    [[tid] for tid in token_ids],
                    dtype=torch.long,
                    device=self.device,
                )

                outputs = self._model(input_ids, output_hidden_states=True)
                # last hidden state shape: (batch_size, seq_len=1, hidden_size)
                # Take position 0 (the only token) for each item in the batch.
                batch_hidden = outputs.hidden_states[-1][:, 0, :].cpu().numpy()

                for i, (token_str, _) in enumerate(batch):
                    hidden_states_dict[token_str] = batch_hidden[i].tolist()

                if progress_callback:
                    progress_callback(batch_end, total)

        return hidden_states_dict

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
        """Generate text and return trajectory with top-p/top-k logits at each step.

        Sampling pipeline
        -----------------
        1. Raw logits  – model output at the last token position
        2. Temperature – logits = logits / temperature
                         (when temperature=1.0 this is a no-op)
        3. Full softmax – full_probs = softmax(logits)  [vocabulary-wide]
        4. Entropy     – H = -Σ p·log(p) over full_probs  (true model uncertainty)
        5. Top-p filter – keep the smallest prefix of tokens sorted by probability
                          whose cumulative probability ≥ top_p  (nucleus sampling)
        6. Top-k cap   – selection_size = min(top_k, nucleus_size)
        7. Token selection – GREEDY: always pick selected_indices[0, 0], the highest-
                             probability token in the filtered set.  This is
                             deterministic, NOT stochastic sampling.
        8. Report values  – TokenInfo.logit      = temperature-scaled logit (step 2)
                            TokenInfo.probability = full_probs value (step 3),
                            NOT re-normalised after filtering
                            TrajectoryStep.entropy  = Shannon entropy (step 4)
                            top_k_tokens          = min(top_k, nucleus_size) entries
                            ordered by probability (highest first)

        Stop conditions (checked in order):
        - EOS token from the model's tokenizer
        - Any user-defined stop_sequences found at the end of generated text
        - Repetition detected over the last repetition_window tokens

        Trajectory embedding space
        --------------------------
        The ``embedding`` field of each :class:`GenerationStep` is the **last hidden
        state** of the generated token in its full context (the hidden state at the
        last sequence position, after all transformer layers).  This is the same
        embedding space as :meth:`embed` (``last_hidden_states``), and is consistent
        with a vocabulary UMAP fitted via :meth:`get_vocab_hidden_states`.

        If the vocabulary UMAP was fitted on **input embeddings** (default, via
        :meth:`get_vocab_embeddings`), projecting trajectory embeddings through it is
        semantically inconsistent — the two spaces differ despite having the same
        dimensionality.  Re-fit with ``embedding_space="last_hidden_states"`` for a
        consistent visualisation, or treat trajectory positions as approximate.

        Provider notes
        --------------
        * 'huggingface' provider: full pipeline above, real logits.
        * 'llama-cpp'   provider: placeholder logit/probability values (see ADR-009).
        * 'mock'        provider: random values, for testing only.
        """
        if self._model is None or self._tokenizer is None:
            raise RuntimeError("Model not loaded")

        torch = _import_torch()
        
        # Encode prompt
        input_ids = self._tokenizer.encode(prompt, return_tensors="pt").to(self.device)
        
        steps = []
        generated_text = ""  # Accumulate generated text for stop sequence matching
        generated_token_ids: list[int] = []  # Track token IDs for repetition detection
        
        past_key_values = None
        current_input_ids = input_ids
        
        with torch.no_grad():
            # Generate token by token to capture trajectory
            for step in range(max_tokens):
                # Step 1: Get logits for next token using KV cache (O(1) per step).
                # output_hidden_states=True is cheap here: with KV cache the input is
                # a single token, so each hidden state tensor is (1, 1, hidden_size).
                outputs = self._model(
                    current_input_ids,
                    past_key_values=past_key_values,
                    use_cache=True,
                    output_hidden_states=True,
                )
                past_key_values = outputs.past_key_values
                logits = outputs.logits[:, -1, :]  # Only last position

                # Step 2: Apply temperature scaling
                # After this point 'logits' are temperature-scaled; that is
                # what TokenInfo.logit stores (not the raw pre-scaling value).
                if temperature != 1.0:
                    logits = logits / temperature

                # Step 3: Compute softmax on FULL logits (before any filtering)
                full_probs = torch.softmax(logits, dim=-1)
                
                # Step 4: Calculate Shannon entropy on full distribution
                # H = -sum(p * log(p)) for p > 0
                log_probs = torch.log(full_probs + 1e-10)  # Add epsilon to avoid log(0)
                entropy = -torch.sum(full_probs * log_probs, dim=-1).item()

                # Sort tokens by probability for nucleus selection
                sorted_probs, sorted_indices = torch.sort(full_probs, descending=True, dim=-1)
                cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

                # Step 5: Select nucleus tokens until cumulative probability reaches top_p
                nucleus_cutoff = torch.nonzero(
                    cumulative_probs[0] >= top_p,
                    as_tuple=False,
                )
                if nucleus_cutoff.numel() > 0:
                    nucleus_size = nucleus_cutoff[0].item() + 1
                else:
                    nucleus_size = sorted_probs.size(-1)

                # Step 6: Cap at top_k while preserving nucleus ordering
                selection_size = min(max(1, top_k), nucleus_size)
                selected_indices = sorted_indices[:, :selection_size]

                # Step 7: Greedy selection — always pick the highest-probability
                # token in the filtered set (index 0 after descending sort).
                # This is deterministic; the generation is NOT stochastic.
                next_token_id = selected_indices[0, 0].item()
                next_token_text = self._tokenizer.decode(next_token_id)

                # Step 8: Build token info using ORIGINAL probabilities (from full_probs)
                # These are NOT re-normalised — they are slices of the full distribution.
                top_k_tokens = []
                for i in range(selection_size):
                    idx = selected_indices[0, i].item()
                    original_prob = full_probs[0, idx].item()  # Use original probability
                    original_logit = logits[0, idx].item()
                    token_text = self._tokenizer.decode(idx)
                    top_k_tokens.append(TokenInfo(
                        id=idx,
                        text=token_text,
                        logit=original_logit,
                        probability=original_prob,  # Original probability, not re-normalized
                    ))

                # Capture the last hidden state of the newly generated token.
                # With KV cache the model only processed this single token, so
                # hidden_states[-1] has shape (1, 1, hidden_size) — position -1 is it.
                # This places trajectory embeddings in the last_hidden_states space,
                # consistent with embed() and get_vocab_hidden_states().
                last_hidden = outputs.hidden_states[-1][:, -1, :]
                embedding = last_hidden.squeeze(0).cpu().numpy().tolist()

                # Create generation step with entropy
                generation_step = GenerationStep(
                    step=step,
                    token=TokenInfo(
                        id=next_token_id,
                        text=next_token_text,
                        logit=logits[0, next_token_id].item(),
                        probability=full_probs[0, next_token_id].item(),  # Original probability
                    ),
                    top_k_tokens=top_k_tokens,
                    embedding=embedding,
                    entropy=entropy,  # Shannon entropy of full distribution
                )
                steps.append(generation_step)

                # Track generated content for stop conditions
                generated_text += next_token_text
                generated_token_ids.append(next_token_id)

                # Prepare input for next iteration (only the new token, thanks to KV cache)
                next_token_tensor = torch.tensor([[next_token_id]], device=self.device)
                current_input_ids = next_token_tensor

                # Stop if EOS token
                eos_id = self._tokenizer.eos_token_id
                if eos_id is not None:
                    if isinstance(eos_id, list) and next_token_id in eos_id:
                        break
                    elif next_token_id == eos_id:
                        break

                # Stop if any custom stop sequence is found
                if stop_sequences:
                    if any(generated_text.endswith(seq) for seq in stop_sequences):
                        break

                # Stop on repetition: check if last N tokens form a repeating pattern
                if repetition_window and len(generated_token_ids) >= 3:
                    if self._detect_repetition(generated_token_ids, repetition_window):
                        break

        return steps

    @staticmethod
    def _detect_repetition(token_ids: list[int], max_cycle_len: int) -> bool:
        """Detect if the end of the sequence contains a repeating pattern.
        
        A repeating pattern is defined as any sequence of tokens (up to max_cycle_len)
        that repeats consecutively at least 3 times at the very end of the sequence.
        
        For example, if max_cycle_len=24, it will catch a 5-token cycle 
        that repeats 3 times (15 tokens total).
        """
        # We need at least 3 tokens to have a cycle of 1 repeat 3 times
        if len(token_ids) < 3:
            return False
            
        # Check all possible cycle lengths from 1 up to max_cycle_len
        # (or up to len(token_ids)//3, whichever is smaller)
        max_possible_cycle = min(max_cycle_len, len(token_ids) // 3)
        
        for cycle_len in range(1, max_possible_cycle + 1):
            # Extract the presumed repeating pattern from the very end
            pattern = token_ids[-cycle_len:]
            
            # Check if this exact pattern appears 3 times in a row at the end
            if token_ids[-(cycle_len * 3):] == pattern * 3:
                return True
                
        return False


__all__ = ["HuggingFaceProvider"]
