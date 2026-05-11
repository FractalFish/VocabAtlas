from .base import AnnotationProvider


class WordNetAnnotationProvider(AnnotationProvider):
    """Annotates tokens with NLTK WordNet supersense categories."""

    ANNOTATOR_LABEL = "WordNet Supersenses"

    def annotate(self, token_texts: list[str]) -> tuple[list[int], list[str]]:
        import nltk
        for pkg in ("wordnet", "omw-1.4"):
            try:
                nltk.data.find(f"corpora/{pkg}")
            except LookupError:
                raise RuntimeError(
                    f"NLTK corpus '{pkg}' is not installed. "
                    "Pre-install it at build time: python -m nltk.downloader wordnet omw-1.4"
                )
        from nltk.corpus import wordnet as wn

        valid_indices: list[int] = []
        labels: list[str] = []
        for i, tok in enumerate(token_texts):
            word = tok.lstrip("Ġ▁").lstrip("##").strip().lower()
            if not word.isalpha() or len(word) < 2:
                continue
            synsets = wn.synsets(word)
            if synsets:
                valid_indices.append(i)
                labels.append(synsets[0].lexname())
        return valid_indices, labels
