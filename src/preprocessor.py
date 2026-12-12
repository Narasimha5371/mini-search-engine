"""Text normalization, regex tokenization, and stop-word filtering."""

from __future__ import annotations

import re
import unicodedata

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_CITATION_RE = re.compile(r"\[[0-9]+\]")
_TOKEN_RE = re.compile(r"[a-z0-9]+")

DEFAULT_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "about", "above", "after", "again", "against", "all", "am", "an",
        "and", "any", "are", "aren", "as", "at", "be", "because", "been",
        "before", "being", "below", "between", "both", "but", "by", "can",
        "cannot", "could", "couldn", "did", "didn", "do", "does", "doesn",
        "doing", "don", "down", "during", "each", "few", "for", "from",
        "further", "had", "hadn", "has", "hasn", "have", "haven", "having",
        "he", "her", "here", "hers", "herself", "him", "himself", "his", "how",
        "i", "if", "in", "into", "is", "isn", "it", "its", "itself", "just",
        "ll", "m", "ma", "me", "mightn", "more", "most", "mustn", "my",
        "myself", "needn", "no", "nor", "not", "now", "o", "of", "off", "on",
        "once", "only", "or", "other", "our", "ours", "ourselves", "out",
        "over", "own", "re", "s", "same", "shan", "she", "should", "shouldn",
        "so", "some", "such", "t", "than", "that", "the", "their", "theirs",
        "them", "themselves", "then", "there", "these", "they", "this",
        "those", "through", "to", "too", "under", "until", "up", "ve", "very",
        "was", "wasn", "we", "were", "weren", "what", "when", "where", "which",
        "while", "who", "whom", "why", "will", "with", "won", "would",
        "wouldn", "y", "you", "your", "yours", "yourself", "yourselves",
    }
)


class Preprocessor:
    """Deterministic text preprocessor shared across indexing and querying."""

    def __init__(
        self,
        remove_stopwords: bool = True,
        stopwords: frozenset[str] | None = None,
    ) -> None:
        self.remove_stopwords = remove_stopwords
        self.stopwords = DEFAULT_STOPWORDS if stopwords is None else stopwords

    def tokenize(self, text: str) -> list[str]:
        """Normalize, strip markup/citations, lowercase, and extract tokens."""
        if not text:
            return []

        normalized = unicodedata.normalize("NFKC", text)
        cleaned = _HTML_TAG_RE.sub(" ", normalized)
        cleaned = _CITATION_RE.sub(" ", cleaned)
        lowered = cleaned.lower()
        tokens = _TOKEN_RE.findall(lowered)

        if self.remove_stopwords:
            return [tok for tok in tokens if tok not in self.stopwords]
        return tokens
