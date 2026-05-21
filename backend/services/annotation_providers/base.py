from abc import ABC, abstractmethod


class AnnotationProvider(ABC):
    """Abstract base for vocabulary annotation backends.

    Concrete implementations map token strings to categorical labels
    (e.g. WordNet supersenses). The contract is intentionally minimal so
    that any labelling system can be plugged in without changing callers.
    """

    ANNOTATOR_LABEL: str = "Unknown"

    def __init__(self, **kwargs):
        pass

    @abstractmethod
    def annotate(self, token_texts: list[str]) -> tuple[list[int], list[str]]:
        """Assign labels to a subset of token strings.

        Args:
            token_texts: Raw token strings from the vocabulary (may include
                BPE prefixes such as Ġ, ▁, ##).

        Returns:
            A 2-tuple ``(valid_indices, labels)`` where ``valid_indices[i]``
            is the position in *token_texts* and ``labels[i]`` is its label.
            Only tokens that can be labelled are included.
        """
