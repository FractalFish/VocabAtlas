"""
Vocabulary UMAP Service
Pre-fits UMAP on full vocabulary for consistent coordinate space across generations.

This is the foundation for meaningful visualization (ADR-008):
- Fit UMAP once on all vocabulary embeddings
- Use transform() for trajectory tokens (not fit_transform)
- Cache fitted model and positions to disk for persistence
"""
import numpy as np
import logging
import hashlib
import os
import threading
import gc
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass

import joblib
import umap
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


@dataclass
class VocabularyCache:
    """Cached vocabulary UMAP data."""
    model_hash: str  # Hash of model name + vocab size for cache invalidation
    model_name: str  # Original model name for display
    token_ids: List[int]  # Token ID for each position
    token_texts: List[str]  # Token text for each position
    positions_3d: np.ndarray  # Shape: (vocab_size, 3)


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
        random_state: int = 123,
        cache_dir: Optional[Path] = None,
        max_vocab_size: Optional[int] = None,
    ):
        """Initialize the vocabulary UMAP service.
        
        Args:
            n_components: Target dimensions (3 for 3D visualization)
            n_neighbors: UMAP n_neighbors parameter
            min_dist: UMAP min_dist parameter
            metric: Distance metric
            random_state: Seed for reproducibility
            cache_dir: Directory for caching fitted model and positions
            max_vocab_size: Maximum vocabulary size to prevent OOM (None = unlimited)
        """
        self.n_components = n_components
        self.n_neighbors = n_neighbors
        self.min_dist = min_dist
        self.metric = metric
        self.random_state = random_state
        self.cache_dir = cache_dir or _get_default_cache_dir()
        self.max_vocab_size = max_vocab_size
        
        self._reducer: Optional[umap.UMAP] = None
        self._scaler: Optional[StandardScaler] = None
        self._cache: Optional[VocabularyCache] = None
        self._model_hash: Optional[str] = None
    
    def _compute_model_hash(self, model_name: str, vocab_size: int) -> str:
        """Compute hash for cache invalidation."""
        key = f"{model_name}:{vocab_size}:{self.n_neighbors}:{self.min_dist}"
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
    
    def is_fitted(self, model_name: str, vocab_size: int) -> bool:
        """Check if UMAP is fitted for this model."""
        model_hash = self._compute_model_hash(model_name, vocab_size)
        
        # Check in-memory cache
        if self._model_hash == model_hash and self._cache is not None:
            return True
        
        # Check disk cache
        umap_path, scaler_path, positions_path = self._get_cache_paths(model_hash)
        return umap_path.exists() and scaler_path.exists() and positions_path.exists()
    
    def fit(
        self,
        vocab_embeddings: Dict[str, List[float]],
        model_name: str,
    ) -> VocabularyCache:
        """Fit UMAP on full vocabulary embeddings.
        
        Args:
            vocab_embeddings: Dict mapping token text to embedding vector
            model_name: Model identifier for cache key
            
        Returns:
            VocabularyCache with positions for all tokens
        """
        vocab_size = len(vocab_embeddings)
        
        # Limit vocab size if max_vocab_size is set (prevents OOM)
        if self.max_vocab_size and vocab_size > self.max_vocab_size:
            logger.warning(
                "Vocabulary size %d exceeds max_vocab_size %d, sampling subset",
                vocab_size, self.max_vocab_size
            )
            # Sample tokens evenly across the vocabulary
            indices = np.linspace(0, vocab_size - 1, self.max_vocab_size, dtype=int)
            vocab_embeddings = {k: vocab_embeddings[k] for k in list(vocab_embeddings.keys())[::max(1, vocab_size // self.max_vocab_size)][:self.max_vocab_size]}
            vocab_size = len(vocab_embeddings)
        
        model_hash = self._compute_model_hash(model_name, vocab_size)
        
        logger.info(
            "Fitting vocabulary UMAP for %s (%d tokens, hash=%s)...",
            model_name, vocab_size, model_hash
        )
        
        # Convert to arrays with explicit float32 to save memory
        token_texts = list(vocab_embeddings.keys())
        embeddings = np.array([vocab_embeddings[t] for t in token_texts], dtype=np.float32)
        
        # We need token IDs - for now, use index as pseudo-ID
        # In practice, the provider should give us token_id -> embedding mapping
        token_ids = list(range(vocab_size))
        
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
            token_ids=token_ids,
            token_texts=token_texts,
            positions_3d=positions_3d,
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
            )
        except (PermissionError, OSError) as e:
            logger.error("Failed to save vocabulary UMAP cache: %s", e)
            raise
        
        logger.info("Vocabulary UMAP cache saved to %s", self.cache_dir)
    
    def load(self, model_name: str, vocab_size: int) -> Optional[VocabularyCache]:
        """Load cached UMAP model and positions.
        
        Args:
            model_name: Model identifier
            vocab_size: Expected vocabulary size
            
        Returns:
            VocabularyCache if found, None otherwise
        """
        model_hash = self._compute_model_hash(model_name, vocab_size)
        
        # Check in-memory cache first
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
            self._cache = VocabularyCache(
                model_hash=model_hash,
                model_name=cached_model_name,
                token_ids=data["token_ids"].tolist(),
                token_texts=data["token_texts"].tolist(),
                positions_3d=data["positions_3d"],
            )
            self._model_hash = model_hash
            
            logger.info("Loaded vocabulary UMAP cache (%d tokens)", len(self._cache.token_ids))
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
                # Read config from environment
                max_vocab_size = os.environ.get("MAX_VOCAB_SIZE")
                max_vocab_size = int(max_vocab_size) if max_vocab_size else None
                
                _vocabulary_umap_service = VocabularyUMAPService(
                    max_vocab_size=max_vocab_size,
                )
    return _vocabulary_umap_service


__all__ = ["VocabularyUMAPService", "VocabularyCache", "get_vocabulary_umap_service"]
