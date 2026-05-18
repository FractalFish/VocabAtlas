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
        """Set status to loading model (compact single message).
        
        Args:
            model_name: Short display name (last segment of model ID)
            cached: True if model weights already on disk
        """
        with self._state_lock:
            prefix = "Loading" if cached else "Downloading"
            self._state = StatusState(
                stage=LoadingStage.LOADING_MODEL,
                message=f"{prefix} {model_name}...",
                model_name=model_name,
                started_at=datetime.now(),
            )
    
    def set_model_progress(self, message: str, progress: Optional[float] = None) -> None:
        """Update the full status message and optional progress bar value."""
        with self._state_lock:
            self._state.message = message
            if progress is not None:
                self._state.progress = progress
    
    def set_extracting_embeddings(self, vocab_size: int) -> None:
        """Set status to extracting vocabulary embeddings (compact)."""
        with self._state_lock:
            self._state.stage = LoadingStage.EXTRACTING_EMBEDDINGS
            self._state.message = "Extracting embeddings..."
            self._state.progress = 0.0
            self._state.vocab_size = vocab_size
    
    def set_extraction_progress(self, processed: int, total: int) -> None:
        """Update embedding extraction progress (compact: percentage only)."""
        with self._state_lock:
            if total > 0:
                pct = round(processed / total * 100)
                self._state.message = f"Extracting embeddings... {pct}%"
                self._state.progress = processed / total
    
    def set_fitting_umap(self, n_tokens: int) -> None:
        """Set status to fitting UMAP (compact)."""
        with self._state_lock:
            self._state.stage = LoadingStage.FITTING_UMAP
            self._state.message = "Fitting UMAP..."
            self._state.progress = None
    
    def set_umap_progress(self, epoch: int, total: int, phase: str = "epoch") -> None:
        """Update UMAP fitting progress (compact, phase-aware).
        
        Args:
            epoch: Current step (epoch or NN descent iteration)
            total: Total steps
            phase: Phase label — 'nn' for neighbor search, 'epoch' for embedding
        """
        with self._state_lock:
            if phase == "nn":
                self._state.message = f"Fitting UMAP... Neighbors {epoch}/{total}"
            else:
                self._state.message = f"Fitting UMAP... Epoch {epoch}/{total}"
            self._state.progress = epoch / total
    
    def set_annotating_vocabulary(self, n_tokens: int) -> None:
        """Set status to annotating vocabulary tokens (compact)."""
        with self._state_lock:
            self._state.stage = LoadingStage.ANNOTATING_VOCABULARY
            self._state.message = "Annotating vocabulary..."
            self._state.progress = None
    
    def set_ready(self) -> None:
        """Set status to ready."""
        with self._state_lock:
            self._state.stage = LoadingStage.READY
            self._state.message = "Ready"
            self._state.progress = 1.0
            self._state.error = None
    
    def set_error(self, error: str) -> None:
        """Set error state."""
        with self._state_lock:
            self._state.stage = LoadingStage.ERROR
            self._state.error = error
            self._state.message = f"Error: {error}"


def get_status_tracker() -> StatusTracker:
    """Get the global status tracker instance."""
    return StatusTracker()
