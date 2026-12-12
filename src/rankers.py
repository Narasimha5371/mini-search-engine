"""Ranking algorithms: Simple Keyword Match, Cosine TF-IDF, and Brute-Force baseline."""

from __future__ import annotations

import heapq
import math
from abc import ABC, abstractmethod
from collections import Counter, defaultdict

from .index import InvertedIndex


class BaseRanker(ABC):
    """Abstract base class for all search rankers."""

    @abstractmethod
    def name(self) -> str:
        """Return human-readable ranker name."""

    @abstractmethod
    def rank(
        self,
        query_tokens: list[str],
        index: InvertedIndex,
        top_k: int = 5,
    ) -> list[tuple[int, float]]:
        """Return up to `top_k` `(doc_id, score)` pairs sorted by relevance."""


class KeywordMatchRanker(BaseRanker):
    """Scores candidate documents by summing raw term frequencies of unique query terms."""

    def name(self) -> str:
        return "Keyword Match"

    def rank(
        self,
        query_tokens: list[str],
        index: InvertedIndex,
        top_k: int = 5,
    ) -> list[tuple[int, float]]:
        if not query_tokens or top_k <= 0 or index.num_docs == 0:
            return []

        unique_terms = set(query_tokens)
        scores: dict[int, int] = defaultdict(int)
        matched_unique: dict[int, int] = defaultdict(int)

        for term in unique_terms:
            postings = index.postings.get(term)
            if not postings:
                continue
            for doc_id, raw_tf in postings.items():
                scores[doc_id] += raw_tf
                matched_unique[doc_id] += 1

        if not scores:
            return []

        # heapq.nlargest selects largest keys; negate doc_id for ascending tie-break.
        top_docs = heapq.nlargest(
            top_k,
            scores.items(),
            key=lambda item: (item[1], matched_unique[item[0]], -item[0]),
        )
        return [(doc_id, float(score)) for doc_id, score in top_docs]


class TFIDFRanker(BaseRanker):
    """Cosine-normalized TF-IDF ranker operating strictly over posting-list candidates."""

    def name(self) -> str:
        return "TF-IDF"

    def rank(
        self,
        query_tokens: list[str],
        index: InvertedIndex,
        top_k: int = 5,
    ) -> list[tuple[int, float]]:
        if not query_tokens or top_k <= 0 or index.num_docs == 0:
            return []

        q_len = len(query_tokens)
        q_counts = Counter(query_tokens)

        q_weights: dict[str, float] = {}
        q_norm_sq = 0.0
        for term, q_raw_tf in q_counts.items():
            idf = index.idf_cache.get(term)
            if idf is None:
                continue
            w_q = (q_raw_tf / q_len) * idf
            q_weights[term] = w_q
            q_norm_sq += w_q * w_q

        if not q_weights or q_norm_sq == 0.0:
            return []

        q_norm = math.sqrt(q_norm_sq)
        dot_products: dict[int, float] = defaultdict(float)

        for term, w_q in q_weights.items():
            postings = index.postings.get(term)
            if not postings:
                continue
            idf = index.idf_cache[term]
            for doc_id, d_raw_tf in postings.items():
                meta = index.doc_store[doc_id]
                if meta.token_count == 0:
                    continue
                w_d = (d_raw_tf / meta.token_count) * idf
                dot_products[doc_id] += w_q * w_d

        if not dot_products:
            return []

        cosine_scores: list[tuple[int, float]] = []
        for doc_id, dot in dot_products.items():
            d_norm = index.doc_store[doc_id].tfidf_norm
            if d_norm > 0.0:
                cosine_scores.append((doc_id, dot / (q_norm * d_norm)))

        if not cosine_scores:
            return []

        top_docs = heapq.nlargest(
            top_k,
            cosine_scores,
            key=lambda item: (item[1], -item[0]),
        )
        return top_docs


class BruteForceRanker(BaseRanker):
    """Linear-scan O(T) TF-IDF baseline without inverted index posting lookups."""

    def __init__(self, doc_tokens: dict[int, list[str]]) -> None:
        self.doc_tokens = doc_tokens

    def name(self) -> str:
        return "Brute-Force TF-IDF"

    def rank(
        self,
        query_tokens: list[str],
        index: InvertedIndex,
        top_k: int = 5,
    ) -> list[tuple[int, float]]:
        if not query_tokens or top_k <= 0 or not self.doc_tokens:
            return []

        q_len = len(query_tokens)
        q_counts = Counter(query_tokens)
        q_weights: dict[str, float] = {}
        q_norm_sq = 0.0

        for term, q_raw_tf in q_counts.items():
            idf = index.idf_cache.get(term)
            if idf is None:
                continue
            w_q = (q_raw_tf / q_len) * idf
            q_weights[term] = w_q
            q_norm_sq += w_q * w_q

        if not q_weights or q_norm_sq == 0.0:
            return []

        q_norm = math.sqrt(q_norm_sq)
        scores: list[tuple[int, float]] = []

        for doc_id, tokens in self.doc_tokens.items():
            d_len = len(tokens)
            if d_len == 0:
                continue
            d_counts = Counter(tokens)
            dot = 0.0
            for term, w_q in q_weights.items():
                d_raw_tf = d_counts.get(term, 0)
                if d_raw_tf > 0:
                    w_d = (d_raw_tf / d_len) * index.idf_cache[term]
                    dot += w_q * w_d
            if dot > 0.0:
                d_norm = index.doc_store[doc_id].tfidf_norm
                if d_norm > 0.0:
                    scores.append((doc_id, dot / (q_norm * d_norm)))

        if not scores:
            return []

        return heapq.nlargest(
            top_k,
            scores,
            key=lambda item: (item[1], -item[0]),
        )
