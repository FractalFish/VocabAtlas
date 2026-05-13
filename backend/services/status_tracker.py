"""
Global status tracker for long-running operations.

Provides a thread-safe way to track progress of model loading and vocabulary UMAP fitting.
Frontend can poll /api/status to get current stage and progress.
"""
import threading
from enum import Enum
from dataclasses import dataclass, field
from typing import Optional
from datetime import datetime


class LoadingStage(str, Enum):
    """Loading stages for the application."""
    IDLE = "idle"
    LOADING_MODEL = "loading_model"
    EXTRACTING_EMBEDDINGS = "extracting_embeddings"
    FITTING_UMAP = "fitting_umap"
    ANNOTATING_VOCABULARY = "annotating_vocabulary"
    READY = "ready"
    ERROR = "error"


@dataclass
class StatusState:
    """Current status state."""
    stage: LoadingStage = LoadingStage.IDLE
    message: str = "Initializing..."
    progress: Optional[float] = None  # 0.0 to 1.0, None if indeterminate
    detail: Optional[str] = None  # Additional detail like "Loading weights: 80%"
    error: Optional[str] = None
    started_at: Optional[datetime] = None
    model_name: Optional[str] = None
    vocab_size: Optional[int] = None


class StatusTracker:
    """Thread-safe status tracker singleton."""
    
    _instance: Optional['StatusTracker'] = None
    _lock = threading.Lock()
    
    def __new__(cls) -> 'StatusTracker':
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._state = StatusState()
                    cls._instance._state_lock = threading.Lock()
        return cls._instance
    
    def get_state(self) -> StatusState:
        """Get current status state (thread-safe copy)."""
        with self._state_lock:
            return StatusState(
                stage=self._state.stage,
                message=self._state.message,
                progress=self._state.progress,
                detail=self._state.detail,
                error=self._state.error,
                started_at=self._state.started_at,
                model_name=self._state.model_name,
                vocab_size=self._state.vocab_size,
            )
    
    def set_idle(self) -> None:
        """Reset to idle state."""
        with self._state_lock:
            self._state = StatusState(
                stage=LoadingStage.IDLE,
                message="Idle",
            )
    
    def set_loading_model(self, model_name: str, cached: bool = False) -> None:
        """Set status to loading model.
        
        Args:
            model_name: Display name of the model
            cached: True if model weights already on disk, False if downloading
        """
        with self._state_lock:
            prefix = "Loading" if cached else "Downloading"
            self._state = StatusState(
                stage=LoadingStage.LOADING_MODEL,
                message=f"{prefix} {model_name}...",
                model_name=model_name,
                started_at=datetime.now(),
            )
    
    def set_model_progress(self, progress: Optional[float] = None, detail: str = "") -> None:
        """Update model loading progress or an indeterminate detail message."""
        with self._state_lock:
            self._state.progress = progress
            if detail:
                self._state.detail = detail
    
    def set_extracting_embeddings(self, vocab_size: int) -> None:
        """Set status to extracting vocabulary embeddings."""
        with self._state_lock:
            self._state.stage = LoadingStage.EXTRACTING_EMBEDDINGS
            self._state.message = f"Extracting embeddings for {vocab_size:,} tokens"
            self._state.vocab_size = vocab_size
            self._state.progress = 0.0  # Start at 0%
            self._state.detail = "Starting extraction..."
    
    def set_extraction_progress(self, processed: int, total: int) -> None:
        """Update embedding extraction progress."""
        with self._state_lock:
            if total > 0:
                self._state.progress = processed / total
                self._state.detail = f"Processed {processed:,} / {total:,} tokens"
    
    def set_fitting_umap(self, n_tokens: int) -> None:
        """Set status to fitting UMAP."""
        with self._state_lock:
            self._state.stage = LoadingStage.FITTING_UMAP
            self._state.message = f"Computing UMAP positions for {n_tokens:,} tokens"
            self._state.progress = None
            self._state.detail = "This may take several minutes..."
    
    def set_umap_progress(self, phase: str, progress: Optional[float] = None) -> None:
        """Update UMAP fitting progress."""
        with self._state_lock:
            self._state.detail = phase
            if progress is not None:
                self._state.progress = progress
    
    def set_annotating_vocabulary(self, n_tokens: int) -> None:
        """Set status to annotating vocabulary tokens."""
        with self._state_lock:
            self._state.stage = LoadingStage.ANNOTATING_VOCABULARY
            self._state.message = f"Annotating {n_tokens:,} tokens"
            self._state.progress = None
            self._state.detail = "Looking up labels…"

    def set_ready(self) -> None:
        """Set status to ready."""
        with self._state_lock:
            self._state.stage = LoadingStage.READY
            self._state.message = "Ready"
            self._state.progress = 1.0
            self._state.detail = None
            self._state.error = None
    
    def set_error(self, error: str) -> None:
        """Set error state."""
        with self._state_lock:
            self._state.stage = LoadingStage.ERROR
            self._state.error = error
            self._state.message = "Error occurred"


def get_status_tracker() -> StatusTracker:
    """Get the global status tracker instance."""
    return StatusTracker()
