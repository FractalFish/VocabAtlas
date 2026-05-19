from .base import AnnotationProvider


class WordNetHypernymAnnotationProvider(AnnotationProvider):
    """Labels tokens using per-cluster optimal WordNet hypernym depth.

    Rather than cutting the hypernym tree at a fixed global depth, the
    aggregation layer searches from ``max_depth`` downward and selects the
    deepest depth at which the cluster's dominant label still covers at
    least ``purity_threshold`` of its WordNet-labelled tokens.  This makes
    each cluster's label as specific as possible while remaining
    representative of the cluster as a whole.

    ``depth`` (the UI slider) caps how deep the search goes.
    ``purity_threshold`` (default 0.5) is the minimum coverage fraction.
    ``include_structural`` adds "numeric"/"punctuation" labels for tokens
    WordNet cannot cover (off by default to keep NMI/ARI taxonomy clean).
    """

    ANNOTATOR_LABEL = "WordNet Concepts"

    def __init__(self, depth: int = 7, min_depth: int = 3,
                 min_purity: float = 0.4, include_structural: bool = False):
        self._max_depth = depth
        self._min_depth = max(1, min(min_depth, depth))
        self._min_purity = min_purity
        self._include_structural = include_structural

    def _ensure_wordnet(self):
        import nltk
        for pkg in ("wordnet", "omw-1.4"):
            try:
                nltk.data.find(f"corpora/{pkg}")
            except LookupError:
                raise RuntimeError(
                    f"NLTK corpus '{pkg}' is not installed. "
                    "Pre-install it at build time: python -m nltk.downloader wordnet omw-1.4"
                )

    def annotate_paths(
        self, token_texts: list[str]
    ) -> tuple[list[int], list[list[str]], list[str | None]]:
        """Single-pass traversal returning full hypernym paths.

        Returns:
            valid_indices: token indices that received a label
            paths: hypernym path (root → synset) as synset-name lists;
                   empty list for structural tokens
            structural_labels: the structural label for non-alphabetic
                tokens when include_structural is True, else None

        The aggregation layer uses this to perform per-cluster depth
        optimisation without re-traversing WordNet.
        """
        self._ensure_wordnet()
        from nltk.corpus import wordnet as wn

        valid_indices: list[int] = []
        paths: list[list[str]] = []
        structural_labels: list[str | None] = []

        for i, tok in enumerate(token_texts):
            word = tok.lstrip("Ġ▁").lstrip("##").strip().lower()
            if not word:
                continue
            if not word.isalpha():
                if self._include_structural:
                    label = "numeric" if word[0].isdigit() else "punctuation"
                    valid_indices.append(i)
                    paths.append([])
                    structural_labels.append(label)
                continue
            if len(word) < 2:
                continue
            synsets = wn.synsets(word)
            if not synsets:
                continue
            synset = synsets[0]
            hypernym_paths = synset.hypernym_paths()
            if hypernym_paths:
                path = min(hypernym_paths, key=len)
                valid_indices.append(i)
                paths.append([s.name() for s in path])
            else:
                valid_indices.append(i)
                paths.append([synset.name()])
            structural_labels.append(None)

        return valid_indices, paths, structural_labels

    def annotate(self, token_texts: list[str]) -> tuple[list[int], list[str]]:
        """Fixed-depth fallback — used by non-cluster callers."""
        valid_indices, paths, structural_labels = self.annotate_paths(token_texts)
        labels: list[str] = []
        for path, struct in zip(paths, structural_labels):
            if struct is not None:
                labels.append(struct)
            elif path:
                depth_idx = min(self._max_depth, len(path) - 1)
                labels.append(path[depth_idx])
            else:
                labels.append("entity.n.01")
        return valid_indices, labels
