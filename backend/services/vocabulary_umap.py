"""
Vocabulary UMAP Service
Pre-fits UMAP on full vocabulary for consistent coordinate space across generations.

This is the foundation for meaningful visualization (ADR-008):
- Fit UMAP once on all vocabulary embeddings
- Use transform() for trajectory tokens (not fit_transform)
- Cache fitted model and positions to disk for persistence

Embedding space note
--------------------
UMAP can be fitted on two different embedding spaces:

``input_embeddings`` (default, fast)
    Token lookup table vectors before any transformer layer.  Context-independent
    and cheap to compute, but represents the *start* of the forward pass, not
    the model's internal processing.

``last_hidden_states`` (recommended for semantic accuracy)
    Last hidden state after the full transformer stack, computed via a
    single-token forward pass per vocabulary token.  Captures what the model
    actually *computes* internally, and is consistent with the trajectory
    embeddings produced by :meth:`HuggingFaceProvider.generate` and the
    multi-token embeddings from :meth:`HuggingFaceProvider.embed`.

The ``embedding_space`` value is included in the cache hash so the two variants
are stored as separate cache entries and never mixed.
"""
import numpy as np
import logging
import hashlib
import os
import threading
import gc
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field

import joblib
import umap
from sklearn.preprocessing import StandardScaler

from .model_provider import EmbeddingSpace

logger = logging.getLogger(__name__)


@dataclass
class VocabularyCache:
    """Cached vocabulary UMAP data."""
    model_hash: str  # Hash of model name + vocab size + embedding_space for cache invalidation
    model_name: str  # Original model name for display
    token_ids: List[int]  # Token ID for each position
    token_texts: List[str]  # Token text for each position
    positions_3d: np.ndarray  # Shape: (vocab_size, 3)
    # Which embedding space was used to fit this UMAP.  Either "input_embeddings"
    # (token lookup table, pre-transformer) or "last_hidden_states" (post-transformer,
    # single-token forward pass).  Determines whether trajectory embeddings from
    # HuggingFaceProvider.generate() can be meaningfully projected via transform().
    embedding_space: EmbeddingSpace = field(default="input_embeddings")


def _get_default_cache_dir() -> Path:
    """Get cross-platform cache directory."""
    # Use XDG_CACHE_HOME on Linux, LOCALAPPDATA on Windows, ~/Library/Caches on macOS
    if os.name == 'nt':  # Windows
        base = Path(os.environ.get('LOCALAPPDATA', Path.home() / 'AppData' / 'Local'))
    else:  # Unix-like
        base = Path(os.environ.get('XDG_CACHE_HOME', Path.home() / '.cache'))
    return base / 'latent_lens'


class VocabularyUMAPService:
    """Service for pre-fitted vocabulary UMAP.
    
    Provides consistent 3D coordinate space for all tokens across generations.
    Caches the fitted UMAP model and positions to disk.
    """
    
    def __init__(
        self,
        n_components: int = 3,
        n_neighbors: int = 15,
        min_dist: float = 0.1,
        metric: str = "euclidean",
        random_state: int = 55,
        cache_dir: Optional[Path] = None,
    ):
        """Initialize the vocabulary UMAP service.

        Args:
            n_components: Target dimensions (3 for 3D visualization)
            n_neighbors: UMAP n_neighbors parameter
            min_dist: UMAP min_dist parameter
            metric: Distance metric
            random_state: Seed for reproducibility
            cache_dir: Directory for caching fitted model and positions
        """
        self.n_components = n_components
        self.n_neighbors = n_neighbors
        self.min_dist = min_dist
        self.metric = metric
        self.random_state = random_state
        self.cache_dir = cache_dir or _get_default_cache_dir()
        
        self._reducer: Optional[umap.UMAP] = None
        self._scaler: Optional[StandardScaler] = None
        self._cache: Optional[VocabularyCache] = None
        self._model_hash: Optional[str] = None
    
    def _compute_model_hash(
        self,
        model_name: str,
        vocab_size: int,
        embedding_space: EmbeddingSpace = "input_embeddings",
    ) -> str:
        """Compute hash for cache invalidation.

        The hash encodes the model identity, vocabulary size, embedding space, and
        all UMAP layout parameters.  Changing any of these produces a different hash
        so the cache is automatically invalidated.
        """
        # Include all layout-affecting parameters so cache is invalidated whenever
        # the UMAP configuration changes (e.g., random_state/seed experiments).
        key = (
            f"{model_name}:{vocab_size}:{embedding_space}:"
            f"{self.n_components}:{self.n_neighbors}:{self.min_dist}:"
            f"{self.metric}:{self.random_state}"
        )
        return hashlib.md5(key.encode()).hexdigest()[:12]
    
    def _get_cache_paths(self, model_hash: str) -> Tuple[Path, Path, Path]:
        """Get paths for cached files."""
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        except (PermissionError, OSError) as e:
            logger.warning("Failed to create cache directory %s: %s", self.cache_dir, e)
            # Fall back to temp directory
            import tempfile
            self.cache_dir = Path(tempfile.gettempdir()) / 'latent_lens'
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        return (
            self.cache_dir / f"vocab_umap_{model_hash}.joblib",
            self.cache_dir / f"vocab_scaler_{model_hash}.joblib",
            self.cache_dir / f"vocab_positions_{model_hash}.npz",
        )
    
    def is_fitted(
        self,
        model_name: str,
        vocab_size: int,
        embedding_space: EmbeddingSpace = "input_embeddings",
    ) -> bool:
        """Check if UMAP is fitted for this model and embedding space."""
        model_hash = self._compute_model_hash(model_name, vocab_size, embedding_space)
        
        # Check in-memory cache
        if self._model_hash == model_hash and self._cache is not None:
            return True
        
        # Check disk cache
        umap_path, scaler_path, positions_path = self._get_cache_paths(model_hash)
        return umap_path.exists() and scaler_path.exists() and positions_path.exists()
    
    def fit(
        self,
        vocab_embeddings: Dict[str, List[float]] | Tuple[List[str], List[int], np.ndarray],
        model_name: str,
        embedding_space: EmbeddingSpace = "input_embeddings",
    ) -> VocabularyCache:
        """Fit UMAP on full vocabulary embeddings.
        
        Args:
            vocab_embeddings: Either:
                - ``Dict[str, List[float]]`` mapping token text to embedding (legacy, from
                  :meth:`ModelProvider.get_vocab_embeddings` or
                  :meth:`HuggingFaceProvider.get_vocab_hidden_states`)
                - ``Tuple[list[str], list[int], np.ndarray]`` (memory-efficient numpy path,
                  from :meth:`HuggingFaceProvider.get_vocab_embeddings_numpy`)
            model_name: Model identifier for cache key.
            embedding_space: Which embedding space the supplied vectors belong to.
                Stored in the cache and included in the hash so the two variants
                (``"input_embeddings"`` and ``"last_hidden_states"``) are cached
                independently and never mixed.

        Returns:
            VocabularyCache with positions for all tokens.
        """
        # Accept both dict (legacy) and tuple (memory-efficient numpy) formats
        if isinstance(vocab_embeddings, tuple):
            token_texts, token_ids, embeddings = vocab_embeddings
            vocab_size = len(token_texts)
            if embeddings.dtype != np.float32:
                embeddings = embeddings.astype(np.float32)
        else:
            vocab_size = len(vocab_embeddings)
            token_texts = list(vocab_embeddings.keys())
            embeddings = np.array([vocab_embeddings[t] for t in token_texts], dtype=np.float32)
            token_ids = list(range(vocab_size))

        model_hash = self._compute_model_hash(model_name, vocab_size, embedding_space)
        
        logger.info(
            "Fitting vocabulary UMAP for %s (%d tokens, space=%s, hash=%s)...",
            model_name, vocab_size, embedding_space, model_hash
        )
        
        # Normalize embeddings
        self._scaler = StandardScaler()
        scaled_embeddings = self._scaler.fit_transform(embeddings)
        
        # Free original embeddings array immediately to save memory
        del embeddings
        gc.collect()
        
        # Fit UMAP with memory-optimized settings for large vocabularies
        actual_neighbors = min(self.n_neighbors, vocab_size - 1)
        self._reducer = umap.UMAP(
            n_components=self.n_components,
            n_neighbors=actual_neighbors,
            min_dist=self.min_dist,
            metric=self.metric,
            random_state=self.random_state,
            verbose=True,  # Show progress for large vocabularies
            low_memory=True,  # Use slower but memory-efficient algorithm
            n_jobs=1,  # Single-threaded to prevent parallel memory explosion
        )

        positions_3d = self._reducer.fit_transform(scaled_embeddings)
        
        # Free scaled embeddings
        del scaled_embeddings
        gc.collect()
        
        logger.info("Vocabulary UMAP fitting complete. Saving to cache...")
        
        # Create cache
        self._cache = VocabularyCache(
            model_hash=model_hash,
            model_name=model_name,
            token_ids=token_ids if isinstance(token_ids, list) else list(token_ids),
            token_texts=token_texts if isinstance(token_texts, list) else list(token_texts),
            positions_3d=positions_3d,
            embedding_space=embedding_space,
        )
        self._model_hash = model_hash
        
        # Save to disk
        self._save_cache(model_hash, model_name)
        
        return self._cache
    
    def _save_cache(self, model_hash: str, model_name: str) -> None:
        """Save fitted model and positions to disk."""
        umap_path, scaler_path, positions_path = self._get_cache_paths(model_hash)
        
        try:
            joblib.dump(self._reducer, umap_path)
            joblib.dump(self._scaler, scaler_path)
            np.savez_compressed(
                positions_path,
                positions_3d=self._cache.positions_3d,
                token_ids=np.array(self._cache.token_ids),
                token_texts=np.array(self._cache.token_texts, dtype=object),
                model_name=np.array([model_name]),  # Store model name
                embedding_space=np.array([self._cache.embedding_space]),  # Store embedding space
            )
        except (PermissionError, OSError) as e:
            logger.error("Failed to save vocabulary UMAP cache: %s", e)
            raise
        
        logger.info("Vocabulary UMAP cache saved to %s", self.cache_dir)
    
    def load(
        self,
        model_name: str,
        vocab_size: int,
        embedding_space: EmbeddingSpace = "input_embeddings",
    ) -> Optional[VocabularyCache]:
        """Load cached UMAP model and positions.
        
        Args:
            model_name: Model identifier.
            vocab_size: Expected vocabulary size.
            embedding_space: Embedding space the cache was fitted on.
                Must match the space used when :meth:`fit` was called, otherwise
                a different (non-existent) hash is computed and ``None`` is returned.
            
        Returns:
            VocabularyCache if found, None otherwise.
        """
        model_hash = self._compute_model_hash(model_name, vocab_size, embedding_space)
        
        # Check in-memory cache
        if self._model_hash == model_hash and self._cache is not None:
            return self._cache
        
        # Try disk cache
        umap_path, scaler_path, positions_path = self._get_cache_paths(model_hash)
        
        if not all(p.exists() for p in [umap_path, scaler_path, positions_path]):
            logger.debug("No vocabulary UMAP cache found for hash %s", model_hash)
            return None
        
        try:
            logger.info("Loading vocabulary UMAP cache from %s", self.cache_dir)
            
            self._reducer = joblib.load(umap_path)
            self._scaler = joblib.load(scaler_path)
            
            data = np.load(positions_path, allow_pickle=True)
            # Get model_name from cache if available, otherwise use the hash
            cached_model_name = data["model_name"][0] if "model_name" in data else model_name
            # Get embedding_space from cache if available, fall back to supplied value
            cached_embedding_space: EmbeddingSpace = (
                str(data["embedding_space"][0])  # type: ignore[assignment]
                if "embedding_space" in data
                else embedding_space
            )
            self._cache = VocabularyCache(
                model_hash=model_hash,
                model_name=cached_model_name,
                token_ids=data["token_ids"].tolist(),
                token_texts=data["token_texts"].tolist(),
                positions_3d=data["positions_3d"],
                embedding_space=cached_embedding_space,
            )
            self._model_hash = model_hash
            
            logger.info(
                "Loaded vocabulary UMAP cache (%d tokens, space=%s)",
                len(self._cache.token_ids),
                self._cache.embedding_space,
            )
            return self._cache
            
        except Exception as e:
            logger.warning("Failed to load vocabulary UMAP cache: %s", e)
            return None
    
    def transform(self, embeddings: List[List[float]]) -> np.ndarray:
        """Transform new embeddings using fitted vocabulary UMAP.
        
        Args:
            embeddings: List of embedding vectors
            
        Returns:
            3D positions as numpy array (n_samples, 3)
            
        Raises:
            RuntimeError: If UMAP is not fitted
        """
        if self._reducer is None or self._scaler is None:
            raise RuntimeError("Vocabulary UMAP not fitted. Call fit() or load() first.")
        
        embeddings_array = np.array(embeddings)
        scaled = self._scaler.transform(embeddings_array)
        return self._reducer.transform(scaled)
    
    def get_positions(self) -> Optional[VocabularyCache]:
        """Get cached vocabulary positions.
        
        Returns:
            VocabularyCache if fitted/loaded, None otherwise
        """
        return self._cache
    
    def get_token_position(self, token_text: str) -> Optional[List[float]]:
        """Get 3D position for a specific token.
        
        Args:
            token_text: Token string
            
        Returns:
            [x, y, z] position or None if not found
        """
        if self._cache is None:
            return None
        
        try:
            idx = self._cache.token_texts.index(token_text)
            return self._cache.positions_3d[idx].tolist()
        except ValueError:
            return None


# Global singleton instance with thread-safe initialization
_vocabulary_umap_service: Optional[VocabularyUMAPService] = None
_vocabulary_umap_lock = threading.Lock()


def get_vocabulary_umap_service() -> VocabularyUMAPService:
    """Get the global vocabulary UMAP service instance (thread-safe)."""
    global _vocabulary_umap_service
    if _vocabulary_umap_service is None:
        with _vocabulary_umap_lock:
            # Double-check after acquiring lock
            if _vocabulary_umap_service is None:
                _vocabulary_umap_service = VocabularyUMAPService()
    return _vocabulary_umap_service


__all__ = ["VocabularyUMAPService", "VocabularyCache", "get_vocabulary_umap_service", "EmbeddingSpace"]
