"""Text helpers shared by the detector and the training script.

Nothing here imports torch, transformers or nltk at module import time, so the
app still starts on a machine where only Flask is installed.
"""

from __future__ import annotations

import logging
import re
from difflib import SequenceMatcher

logger = logging.getLogger(__name__)

_WHITESPACE_RE = re.compile(r"\s+")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_NON_LETTERS_RE = re.compile(r"[^a-zA-Z\s]")
_SENTENCE_END_RE = re.compile(r"[.!?](?=\s|$)")

# Used only when the NLTK corpora are missing. Keeps the fallback usable on a
# machine without internet access.
FALLBACK_STOPWORDS: frozenset[str] = frozenset(
    ["a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any", "are", "aren't", "as", "at", "be", "because", "been", "before", "being", "below", "between", "both", "but", "by", "can", "cannot", "could", "couldn't", "did", "didn't", "do", "does", "doesn't", "doing", "don't", "down", "during", "each", "few", "for", "from", "further", "had", "hadn't", "has", "hasn't", "have", "haven't", "having", "he", "her", "here", "hers", "herself", "him", "himself", "his", "how", "i", "if", "in", "into", "is", "isn't", "it", "its", "itself", "just", "me", "more", "most", "my", "myself", "no", "nor", "not", "of", "off", "on", "once", "only", "or", "other", "ought", "our", "ours", "ourselves", "out", "over", "own", "same", "shan't", "she", "should", "shouldn't", "so", "some", "such", "than", "that", "the", "their", "theirs", "them", "themselves", "then", "there", "these", "they", "this", "those", "through", "to", "too", "under", "until", "up", "very", "was", "wasn't", "we", "were", "weren't", "what", "when", "where", "which", "while", "who", "whom", "why", "will", "with", "won't", "would", "wouldn't", "you", "your", "yours", "yourself", "yourselves"]
)

_stopwords: frozenset[str] | None = None
_lemmatizer = None


def strip_control_chars(text: str) -> str:
    """Remove control characters that break JSON and HTML rendering."""
    return _CONTROL_RE.sub(" ", text or "")


def normalize_whitespace(text: str) -> str:
    """Collapse all runs of whitespace into one space and trim the ends."""
    return _WHITESPACE_RE.sub(" ", strip_control_chars(text)).strip()


def similarity(left: str, right: str) -> float:
    """Return a 0..1 similarity ratio between two short strings."""
    if not left or not right:
        return 0.0
    a = normalize_whitespace(left).lower()
    b = normalize_whitespace(right).lower()
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a, b).ratio()


def truncate_sentences(text: str, limit: int) -> str:
    """Cut ``text`` to at most ``limit`` characters on a sentence boundary.

    The model has a token limit. Cutting in the middle of a word loses signal,
    so the cut is moved back to the last full sentence when one is available.
    """
    cleaned = normalize_whitespace(text)
    if limit <= 0 or len(cleaned) <= limit:
        return cleaned

    window = cleaned[:limit]
    last_end = 0
    for match in _SENTENCE_END_RE.finditer(window):
        last_end = match.end()
    if last_end >= limit // 2:
        return window[:last_end].strip()

    last_space = window.rfind(" ")
    return (window[:last_space] if last_space > 0 else window).strip()


def _load_nltk(allow_download: bool = True) -> tuple[frozenset[str], object | None]:
    """Load NLTK stopwords and the WordNet lemmatiser once per process.

    If NLTK or its corpora are unavailable, a small built-in stopword list and
    an identity lemmatiser are used instead of crashing.
    """
    global _stopwords, _lemmatizer
    if _stopwords is not None:
        return _stopwords, _lemmatizer

    try:
        import nltk
        from nltk.corpus import stopwords
        from nltk.stem import WordNetLemmatizer

        try:
            words = frozenset(stopwords.words("english"))
        except LookupError:
            if not allow_download:
                raise
            logger.info("Downloading NLTK stopwords")
            nltk.download("stopwords", quiet=True)
            words = frozenset(stopwords.words("english"))

        lemmatize = WordNetLemmatizer().lemmatize
        try:
            lemmatize("news")
        except LookupError:
            if allow_download:
                logger.info("Downloading NLTK wordnet corpus")
                nltk.download("wordnet", quiet=True)
            lemmatize("news")
    except Exception as exc:  # noqa: BLE001 - any failure means "use fallback"
        logger.warning("NLTK unavailable (%s); using built-in stopwords", exc)
        _stopwords, _lemmatizer = FALLBACK_STOPWORDS, None
    else:
        _stopwords, _lemmatizer = words, lemmatize
    return _stopwords, _lemmatizer


def legacy_preprocess(text: str, allow_download: bool = True) -> str:
    """Normalise text the same way for training and inference.

    Using one function for both removes the classic train/serve skew.
    With ``allow_download=False`` missing NLTK corpora are not fetched, and the
    built-in stopwords are used instead.
    """
    cleaned = _NON_LETTERS_RE.sub(" ", normalize_whitespace(text)).lower()
    stopwords, lemmatize = _load_nltk(allow_download=allow_download)
    tokens = [token for token in cleaned.split() if len(token) > 1 and token not in stopwords]
    if lemmatize is not None:
        tokens = [lemmatize(token) for token in tokens]
    return " ".join(tokens)
