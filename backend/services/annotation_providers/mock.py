from .base import AnnotationProvider

_SUPERSENSES = [
    "noun.person", "noun.artifact", "noun.animal",
    "verb.motion", "verb.communication",
    "adj.all", "adv.all",
]


class MockAnnotationProvider(AnnotationProvider):
    """Deterministic annotation provider for testing — no external dependencies."""

    ANNOTATOR_LABEL = "Mock (testing)"

    def annotate(self, token_texts: list[str]) -> tuple[list[int], list[str]]:
        valid_indices: list[int] = []
        labels: list[str] = []
        for i, tok in enumerate(token_texts):
            word = tok.strip().lower()
            if word.isalpha() and len(word) >= 2:
                valid_indices.append(i)
                labels.append(_SUPERSENSES[i % len(_SUPERSENSES)])
        return valid_indices, labels
