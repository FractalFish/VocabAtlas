"""
Hugging Face Model Provider
Implementation using Transformers library (GPT-2, Llama, etc.)

NOTE: Dependencies are imported lazily to allow optional installation.
Install with: pip install transformers torch
"""
from functools import lru_cache
from typing import List, Dict, Optional, Callable, TYPE_CHECKING
import os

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

        # Check gated status first — model_info() returns public metadata without auth
        gated = False
        try:
            info = HfApi().model_info(model_id)
            gated = bool(getattr(info, "gated", False))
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
        """Generate embedding for input text using mean pooling of last hidden state."""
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
        """Get embeddings for all tokens in the vocabulary.
        
        Args:
            progress_callback: Optional callback(processed, total) for progress reporting.
        """
        if self._model is None or self._tokenizer is None:
            raise RuntimeError("Model not loaded")

        torch = _import_torch()
        
        vocab = self._tokenizer.get_vocab()
        total = len(vocab)
        embeddings = {}
        
        # Report initial progress
        if progress_callback:
            progress_callback(0, total)

        with torch.no_grad():
            # Process in batches - single GPU->CPU transfer per batch (not per token)
            batch_size = 1000
            items = list(vocab.items())
            
            for batch_start in range(0, total, batch_size):
                batch_end = min(batch_start + batch_size, total)
                batch = items[batch_start:batch_end]
                
                if self._embedding_matrix is not None:
                    # Extract all token IDs for this batch
                    batch_ids = [token_id for _, token_id in batch]
                    # Single bulk GPU->CPU transfer for entire batch
                    batch_embeddings = self._embedding_matrix[batch_ids].cpu().numpy()
                    # Assign to dictionary
                    for i, (token_str, _) in enumerate(batch):
                        embeddings[token_str] = batch_embeddings[i].tolist()
                else:
                    for token_str, _ in batch:
                        embeddings[token_str] = []
                
                # Report progress after each batch
                if progress_callback:
                    progress_callback(batch_end, total)

        return embeddings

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
        
        Probability flow (scientifically correct):
        1. Get raw logits from model
        2. Apply temperature scaling
        3. Compute softmax on FULL logits → full probability distribution
        4. Calculate entropy on full distribution (true model uncertainty)
        5. Apply top-p filter (nucleus sampling)
        6. Apply top-k cap
        7. Store ORIGINAL probabilities (from step 3) for display
        
        Stop conditions (checked in order):
        - EOS token from the model's tokenizer
        - Any user-defined stop_sequences found at the end of generated text
        - Repetition detected over the last repetition_window tokens
        """
        if self._model is None or self._tokenizer is None:
            raise RuntimeError("Model not loaded")

        torch = _import_torch()
        
        # Encode prompt
        input_ids = self._tokenizer.encode(prompt, return_tensors="pt").to(self.device)
        
        steps = []
        generated_text = ""  # Accumulate generated text for stop sequence matching
        generated_token_ids: list[int] = []  # Track token IDs for repetition detection
        
        with torch.no_grad():
            # Generate token by token to capture trajectory
            for step in range(max_tokens):
                # Get logits for next token
                outputs = self._model(input_ids)
                logits = outputs.logits[:, -1, :]  # Only last position

                # Apply temperature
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

                # Step 7: Build token info using ORIGINAL probabilities (from full_probs)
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

                # Sample next token (greedy from top of filtered set)
                next_token_id = selected_indices[0, 0].item()
                next_token_text = self._tokenizer.decode(next_token_id)

                # Get embedding for this token if available
                embedding = None
                if self._embedding_matrix is not None:
                    embedding = self._embedding_matrix[next_token_id].cpu().numpy().tolist()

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

                # Append to input for next iteration
                next_token_tensor = torch.tensor([[next_token_id]], device=self.device)
                input_ids = torch.cat([input_ids, next_token_tensor], dim=1)

                # Stop if EOS token
                if next_token_id == self._tokenizer.eos_token_id:
                    break

                # Stop if any custom stop sequence is found
                if stop_sequences:
                    if any(generated_text.endswith(seq) for seq in stop_sequences):
                        break

                # Stop on repetition: check if last N tokens form a repeating pattern
                if repetition_window and len(generated_token_ids) >= repetition_window:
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
