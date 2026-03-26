"""
Hugging Face Model Provider
Implementation using Transformers library (GPT-2, Llama, etc.)

NOTE: Dependencies are imported lazily to allow optional installation.
Install with: pip install transformers torch
"""
from typing import List, Dict, Optional, TYPE_CHECKING

# Lazy imports - only import when actually needed
if TYPE_CHECKING:
    import torch
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        PreTrainedModel,
        PreTrainedTokenizer,
    )

from ..model_provider import ModelProvider, TokenInfo, GenerationStep


def _import_torch():
    """Lazy import of torch."""
    try:
        import torch
        return torch
    except ImportError:
        raise ImportError(
            "torch not installed. Install with: pip install torch"
        )


def _import_transformers():
    """Lazy import of transformers."""
    try:
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
        )
        return AutoModelForCausalLM, AutoTokenizer
    except ImportError:
        raise ImportError(
            "transformers not installed. Install with: pip install transformers"
        )


class HuggingFaceProvider(ModelProvider):
    """Model provider using Hugging Face Transformers."""

    DEFAULT_MODEL = "gpt2"

    def __init__(
        self,
        model_path: str = "gpt2",
        device: str = "cpu",
        dtype: str = "float32",
    ):
        """Initialize Hugging Face provider.
        
        Args:
            model_path: Model identifier (e.g., 'gpt2', 'meta-llama/Llama-2-7b')
            device: Device to run on ('cuda' or 'cpu')
            dtype: Data type ('float32', 'float16', 'bfloat16')
        """
        super().__init__()
        self.model_path = model_path
        self.device = device
        self.dtype_name = dtype
        self._embedding_matrix = None

    def load_model(self, model_path: str, **kwargs) -> None:
        """Load the Hugging Face model and tokenizer."""
        torch = _import_torch()
        AutoModelForCausalLM, AutoTokenizer = _import_transformers()
        
        self.dtype = getattr(torch, self.dtype_name)
        
        # Check for CUDA
        if self.device == "cuda" and torch.cuda.is_available():
            self.device = "cuda"
        else:
            self.device = "cpu"
        
        self._tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=kwargs.get("trust_remote_code", True),
        )

        # Set padding token if not set
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token

        # Load model
        self._model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=self.dtype,
            device_map=self.device,
            trust_remote_code=kwargs.get("trust_remote_code", True),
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

    def get_vocab_embeddings(self) -> Dict[str, List[float]]:
        """Get embeddings for all tokens in the vocabulary."""
        if self._model is None or self._tokenizer is None:
            raise RuntimeError("Model not loaded")

        torch = _import_torch()
        
        vocab = self._tokenizer.get_vocab()
        embeddings = {}

        with torch.no_grad():
            for token_str, token_id in vocab.items():
                if self._embedding_matrix is not None:
                    emb = self._embedding_matrix[token_id].cpu().numpy().tolist()
                    embeddings[token_str] = emb
                else:
                    embeddings[token_str] = []

        return embeddings

    def generate(
        self,
        prompt: str,
        max_tokens: int = 100,
        temperature: float = 0.7,
        top_k: int = 20,
    ) -> List[GenerationStep]:
        """Generate text and return trajectory with top-k logits at each step."""
        if self._model is None or self._tokenizer is None:
            raise RuntimeError("Model not loaded")

        torch = _import_torch()
        
        # Encode prompt
        input_ids = self._tokenizer.encode(prompt, return_tensors="pt").to(self.device)
        
        steps = []
        
        with torch.no_grad():
            # Generate token by token to capture trajectory
            for step in range(max_tokens):
                # Get logits for next token
                outputs = self._model(input_ids)
                logits = outputs.logits[:, -1, :]  # Only last position

                # Apply temperature
                if temperature != 1.0:
                    logits = logits / temperature

                # Get top-k tokens
                top_k_logits, top_k_indices = torch.topk(logits, top_k, dim=-1)
                
                # Convert to probabilities
                probs = torch.softmax(top_k_logits, dim=-1)

                # Build token info for top-k
                top_k_tokens = []
                for logit, idx, prob in zip(
                    top_k_logits[0], top_k_indices[0], probs[0]
                ):
                    token_text = self._tokenizer.decode(idx.item())
                    top_k_tokens.append(TokenInfo(
                        id=idx.item(),
                        text=token_text,
                        logit=logit.item(),
                        probability=prob.item(),
                    ))

                # Sample next token (greedy for reproducibility)
                next_token_id = top_k_indices[0, 0].item()
                next_token_text = self._tokenizer.decode(next_token_id)

                # Get embedding for this token if available
                embedding = None
                if self._embedding_matrix is not None:
                    embedding = self._embedding_matrix[next_token_id].cpu().numpy().tolist()

                # Create generation step
                generation_step = GenerationStep(
                    step=step,
                    token=TokenInfo(
                        id=next_token_id,
                        text=next_token_text,
                        logit=top_k_logits[0, 0].item(),
                        probability=probs[0, 0].item(),
                    ),
                    top_k_tokens=top_k_tokens,
                    embedding=embedding,
                )
                steps.append(generation_step)

                # Append to input for next iteration
                next_token_tensor = torch.tensor([[next_token_id]], device=self.device)
                input_ids = torch.cat([input_ids, next_token_tensor], dim=1)

                # Stop if EOS token
                if next_token_id == self._tokenizer.eos_token_id:
                    break

        return steps


__all__ = ["HuggingFaceProvider"]