import re
from .base import AnnotationProvider


class TokenTypeAnnotationProvider(AnnotationProvider):
    """Classifies every token by core content — 100% vocabulary coverage.

    Strips BPE prefix markers (Ġ, ▁, ##) before classifying so that GPT-2/
    SentencePiece tokens (where almost every word token starts with Ġ) are
    discriminated by what the token *contains*, not by its position marker.

    Categories (mutually exclusive, applied in order):
      special        — wrapped in < > or [ ] (e.g. <|endoftext|>, [PAD])
      subword-suffix — starts with ## (BERT-style continuation token)
      numeric        — core content is all digits
      punctuation    — core content is all punctuation / symbols
      alphabetic     — core content is all letters
      mixed          — everything else (letters + digits, letters + punct, etc.)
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
        # Classify by core content — strip word-boundary markers first
        core = tok.lstrip('Ġ▁').strip()
        if not core:
            return 'punctuation'
        if core.isdigit():
            return 'numeric'
        if self._PUNCT.match(core):
            return 'punctuation'
        if core.isalpha():
            return 'alphabetic'
        return 'mixed'
