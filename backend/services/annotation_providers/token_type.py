import re
from .base import AnnotationProvider


class TokenTypeAnnotationProvider(AnnotationProvider):
    """Classifies every token by surface form — 100% vocabulary coverage.

    Categories (mutually exclusive, applied in order):
      special        — wrapped in < > (e.g. <|endoftext|>, [PAD])
      subword-suffix — starts with ## (BERT-style continuation)
      numeric        — core (after stripping Ġ/▁) is all digits
      punctuation    — only punctuation / symbols, no letters or digits
      space-prefix   — starts with Ġ or ▁ (word-initial in HF/SP tokenizers)
      alphabetic     — purely alphabetic after stripping any prefix
      mixed          — everything else (alpha + digits/punct, etc.)
    """

    ANNOTATOR_LABEL = "Token Type"

    _SPECIAL = re.compile(r'^<[^>]+>$|^\[[A-Z]+\]$')
    _PUNCT   = re.compile(r'^[^\w\s]+$')

    def annotate(self, token_texts: list[str]) -> tuple[list[int], list[str]]:
        valid_indices: list[int] = []
        labels: list[str] = []
        for i, tok in enumerate(token_texts):
            label = self._classify(tok)
            valid_indices.append(i)
            labels.append(label)
        return valid_indices, labels

    def _classify(self, tok: str) -> str:
        if self._SPECIAL.match(tok):
            return 'special'
        if tok.startswith('##'):
            return 'subword-suffix'
        core = tok.lstrip('Ġ▁').strip()
        if core.isdigit():
            return 'numeric'
        if self._PUNCT.match(tok):
            return 'punctuation'
        if tok.startswith(('Ġ', '▁')):
            return 'space-prefix'
        if core.isalpha():
            return 'alphabetic'
        return 'mixed'
