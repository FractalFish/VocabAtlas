from .base import AnnotationProvider
from .wordnet import WordNetAnnotationProvider
from .wordnet_hypernym import WordNetHypernymAnnotationProvider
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
        "wordnet_synset": WordNetHypernymAnnotationProvider,
        "pos": POSTagAnnotationProvider,
        "token_type": TokenTypeAnnotationProvider,
        "mock": MockAnnotationProvider,
    }

    @classmethod
    def create(cls, annotator: str, **kwargs) -> AnnotationProvider:
        """Instantiate an annotation provider by key.

        Args:
            annotator: Canonical provider key (e.g. ``"wordnet"``).
            **kwargs: Optional constructor arguments forwarded to the provider
                (e.g. ``depth=5`` for ``WordNetHypernymAnnotationProvider``).

        Raises:
            ValueError: If *annotator* is not registered.
        """
        key = annotator.lower()
        if key not in cls._providers:
            available = ", ".join(cls._providers)
            raise ValueError(
                f"Unknown annotator: '{annotator}'. Available: {available}"
            )
        return cls._providers[key](**kwargs)

    @classmethod
    def list_annotators(cls) -> list[str]:
        """Return all registered annotator keys."""
        return list(cls._providers)
