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
import re
import sys
import threading
import gc
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import joblib
import umap
from sklearn.preprocessing import StandardScaler
from core.constants import (
    DEFAULT_UMAP_METRIC,
    DEFAULT_UMAP_MIN_DIST,
    DEFAULT_UMAP_N_COMPONENTS,
    DEFAULT_UMAP_N_NEIGHBORS,
    DEFAULT_UMAP_RANDOM_STATE,
)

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
        n_components: int = DEFAULT_UMAP_N_COMPONENTS,
        n_neighbors: int = DEFAULT_UMAP_N_NEIGHBORS,
        min_dist: float = DEFAULT_UMAP_MIN_DIST,
        metric: str = DEFAULT_UMAP_METRIC,
        random_state: int = DEFAULT_UMAP_RANDOM_STATE,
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
        embedding_space: str = "input_embeddings",
        projection_method: str = "umap",
    ) -> str:
        """Compute hash for cache invalidation."""
        # Include all layout-affecting parameters so cache is invalidated whenever
        # any configuration changes.
        key = (
            f"{model_name}:{vocab_size}:"
            f"{embedding_space}:{projection_method}:"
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
        vocab_embeddings: Dict[str, List[float]] | Tuple[List[str], List[int], np.ndarray],
        model_name: str,
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ) -> VocabularyCache:
        """Fit UMAP on full vocabulary embeddings.
        
        Args:
            vocab_embeddings: Either:
                - Dict[str, List[float]] mapping token text to embedding (legacy)
                - Tuple of (token_texts, token_ids, np.ndarray) (memory-efficient)
            model_name: Model identifier for cache key
            progress_callback: Optional callback(epoch, total_epochs) for UMAP fitting progress
            
        Returns:
            VocabularyCache with positions for all tokens
        """
        # Accept both dict (legacy) and tuple (memory-efficient) formats
        if isinstance(vocab_embeddings, tuple):
            token_texts, token_ids, embeddings = vocab_embeddings
            vocab_size = len(token_texts)
            # Ensure float32
            if embeddings.dtype != np.float32:
                embeddings = embeddings.astype(np.float32)
        else:
            vocab_size = len(vocab_embeddings)
            token_texts = list(vocab_embeddings.keys())
            embeddings = np.array([vocab_embeddings[t] for t in token_texts], dtype=np.float32)
            token_ids = list(range(vocab_size))
        
        model_hash = self._compute_model_hash(model_name, vocab_size)
        
        logger.info(
            "Fitting vocabulary UMAP for %s (%d tokens, hash=%s)...",
            model_name, vocab_size, model_hash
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

        # Capture UMAP verbose output to report epoch progress
        _original_stdout = sys.stdout
        _epoch_re = re.compile(r"completed\s+(\d+)\s*/\s*(\d+)\s+epochs")

        class _StdoutProxy:
            def __init__(self, original, callback, pattern):
                self._original = original
                self._callback = callback
                self._pattern = pattern
                self._buf = ""
                self._last_epoch = 0
                self._last_total = 0

            def write(self, text):
                self._original.write(text)
                if self._callback:
                    self._buf += text
                    # Process complete lines — UMAP writes epoch info
                    # in fragmented write() calls (tab, number, etc.)
                    while "\n" in self._buf:
                        line, self._buf = self._buf.split("\n", 1)
                        m = self._pattern.search(line)
                        if m:
                            self._last_epoch = int(m.group(1))
                            self._last_total = int(m.group(2))
                            self._callback(self._last_epoch, self._last_total)

            def flush(self):
                self._original.flush()

        proxy = None
        success = False
        if progress_callback is not None:
            proxy = _StdoutProxy(_original_stdout, progress_callback, _epoch_re)
            sys.stdout = proxy

        try:
            positions_3d = self._reducer.fit_transform(scaled_embeddings)
            success = True
        finally:
            if proxy is not None:
                # tqdm output is buffered — the final "completed N/N epochs"
                # line may never appear. Fire the final callback manually
                # only if fit_transform completed successfully.
                if success and proxy._last_total > 0 and proxy._last_epoch < proxy._last_total:
                    progress_callback(proxy._last_total, proxy._last_total)
                sys.stdout = _original_stdout
        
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
                _vocabulary_umap_service = VocabularyUMAPService()
    return _vocabulary_umap_service


def evict_vocabulary_cache(model_name: str, cache_dir: Optional[Path] = None) -> tuple[int, int]:
    """Delete all UMAP cache files matching a model name.
    
    Scans the UMAP cache directory for .npz files, checks the stored
    model_name, and deletes all 3 associated files per matching hash.
    
    Args:
        model_name: The HF repo_id to evict (e.g., 'openai-community/gpt2')
        cache_dir: Optional override for cache directory
    
    Returns:
        (files_deleted, bytes_freed)
    """
    if cache_dir is None:
        cache_dir = _get_default_cache_dir()
    
    if not cache_dir.is_dir():
        return (0, 0)
    
    files_deleted = 0
    bytes_freed = 0
    
    # Evict legacy vocab UMAP caches (model_name stored inside .npz)
    for npz_path in sorted(cache_dir.glob("vocab_positions_*.npz")):
        try:
            data = np.load(npz_path, allow_pickle=True, mmap_mode='r')
            cached_name = str(data["model_name"][0]) if "model_name" in data else ""
            data.close()
            
            if cached_name != model_name:
                continue
            
            # Found a match — derive the hash and delete all 3 files
            stem = npz_path.stem
            file_hash = stem.replace("vocab_positions_", "")
            
            umap_path = cache_dir / f"vocab_umap_{file_hash}.joblib"
            scaler_path = cache_dir / f"vocab_scaler_{file_hash}.joblib"
            
            for path in (npz_path, umap_path, scaler_path):
                if path.is_file():
                    bytes_freed += path.stat().st_size
                    path.unlink()
                    files_deleted += 1
                    
        except (OSError, ValueError, KeyError) as e:
            logger.warning("Failed to evict legacy vocab cache for %s: %s", model_name, e)
    
    # Evict projection caches (model name embedded in filename as sanitized prefix)
    model_prefix = model_name.replace("/", "--")
    for pattern in ("projection_umap_*.joblib", "projection_scaler_*.joblib",
                     "projection_positions_*.npz", "projection_pca_*.joblib"):
        for path in sorted(cache_dir.glob(pattern)):
            if model_prefix in path.name:
                try:
                    bytes_freed += path.stat().st_size
                    path.unlink()
                    files_deleted += 1
                except OSError as e:
                    logger.warning("Failed to evict projection cache %s: %s", path, e)
    
    return (files_deleted, bytes_freed)


__all__ = ["VocabularyUMAPService", "VocabularyCache", "get_vocabulary_umap_service", "evict_vocabulary_cache"]
