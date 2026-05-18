from .base import AnnotationProvider
from .wordnet import WordNetAnnotationProvider
from .mock import MockAnnotationProvider
from .token_type import TokenTypeAnnotationProvider
from .pos_tag import POSTagAnnotationProvider


class AnnotationRegistry:
    """Registry for vocabulary annotation backends.

    Follows the same pattern as ``services/providers/registry.py``:
    a ``_providers`` dict maps canonical keys to provider classes, and
    ``create(key)`` returns a fresh instance ready to call ``annotate()``.
    """

    _providers: dict[str, type[AnnotationProvider]] = {
        "wordnet": WordNetAnnotationProvider,
        "pos": POSTagAnnotationProvider,
        "token_type": TokenTypeAnnotationProvider,
        "mock": MockAnnotationProvider,
    }

    @classmethod
    def create(cls, annotator: str) -> AnnotationProvider:
        """Instantiate an annotation provider by key.

        Args:
            annotator: Canonical provider key (e.g. ``"wordnet"``).

        Raises:
            ValueError: If *annotator* is not registered.
        """
        key = annotator.lower()
        if key not in cls._providers:
            available = ", ".join(cls._providers)
            raise ValueError(
                f"Unknown annotator: '{annotator}'. Available: {available}"
            )
        return cls._providers[key]()

    @classmethod
    def list_annotators(cls) -> list[str]:
        """Return all registered annotator keys."""
        return list(cls._providers)
