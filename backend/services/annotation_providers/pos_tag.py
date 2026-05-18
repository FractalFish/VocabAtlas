from .base import AnnotationProvider

# Penn Treebank → Universal POS mapping
_PTB_TO_UPOS: dict[str, str] = {
    'NN': 'NOUN',  'NNS': 'NOUN',  'NNP': 'NOUN',  'NNPS': 'NOUN',
    'VB': 'VERB',  'VBD': 'VERB',  'VBG': 'VERB',
    'VBN': 'VERB', 'VBP': 'VERB',  'VBZ': 'VERB',
    'JJ': 'ADJ',   'JJR': 'ADJ',   'JJS': 'ADJ',
    'RB': 'ADV',   'RBR': 'ADV',   'RBS': 'ADV',
    'PRP': 'PRON', 'PRP$': 'PRON', 'WP': 'PRON',   'WP$': 'PRON',
    'DT': 'DET',   'WDT': 'DET',
    'IN': 'ADP',   'TO': 'PART',
    'CD': 'NUM',
    'CC': 'CCONJ',
    'UH': 'INTJ',
    'FW': 'X',
    'SYM': 'SYM',
    'LS': 'X',
}

_FUNC_TAGS = {
    'CC', 'DT', 'EX', 'IN', 'MD', 'PDT', 'POS', 'PRP', 'PRP$',
    'RP', 'TO', 'UH', 'WDT', 'WP', 'WP$', 'WRB',
}


def _ptb_to_upos(tag: str) -> str:
    if tag in _PTB_TO_UPOS:
        return _PTB_TO_UPOS[tag]
    if tag.startswith('NN'):
        return 'NOUN'
    if tag.startswith('VB'):
        return 'VERB'
    if tag.startswith('JJ'):
        return 'ADJ'
    if tag.startswith('RB'):
        return 'ADV'
    if tag in _FUNC_TAGS:
        return 'FUNC'
    return 'OTHER'


class POSTagAnnotationProvider(AnnotationProvider):
    """Annotates tokens with Universal POS tags using NLTK's averaged perceptron tagger.

    Coverage: word-initial alphabetic tokens (strips Ġ/▁/## BPE markers before tagging).
    Tokens that are purely numeric, punctuation, or sub-word suffixes are skipped
    so that the POS labels are linguistically meaningful.
    """

    ANNOTATOR_LABEL = "POS Tags (NLTK)"

    def annotate(self, token_texts: list[str]) -> tuple[list[int], list[str]]:
        import nltk
        for pkg in ('averaged_perceptron_tagger', 'averaged_perceptron_tagger_eng'):
            try:
                nltk.data.find(f'taggers/{pkg}')
                break
            except LookupError:
                try:
                    nltk.download(pkg, quiet=True)
                    break
                except Exception:
                    continue
        else:
            raise RuntimeError(
                "NLTK POS tagger not available. "
                "Pre-install at build time: python -m nltk.downloader averaged_perceptron_tagger"
            )

        valid_indices: list[int] = []
        words: list[str] = []
        for i, tok in enumerate(token_texts):
            word = tok.lstrip('Ġ▁').lstrip('##').strip().lower()
            if not word.isalpha() or len(word) < 2:
                continue
            valid_indices.append(i)
            words.append(word)

        if not words:
            return [], []

        try:
            tagged = nltk.pos_tag(words)
        except LookupError as exc:
            raise RuntimeError(
                "NLTK POS tagger not available. "
                "Pre-install at build time: python -m nltk.downloader averaged_perceptron_tagger_eng"
            ) from exc
        labels = [_ptb_to_upos(tag) for _, tag in tagged]
        return valid_indices, labels
