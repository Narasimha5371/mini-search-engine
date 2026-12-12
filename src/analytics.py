"""Side-by-side ranker comparison metrics and scaling latency benchmarks."""

from __future__ import annotations

import time
from dataclasses import dataclass

from .engine import SearchEngine, SearchResponse
from .index import InvertedIndex
from .loader import Document
from .preprocessor import Preprocessor
from .rankers import BruteForceRanker, KeywordMatchRanker, TFIDFRanker


@dataclass(slots=True)
class ComparisonResult:
    """Comparison summary between Keyword Match and TF-IDF for a single query."""

    query: str
    keyword_response: SearchResponse
    tfidf_response: SearchResponse
    jaccard_overlap: float
    rank_changes: dict[int, int | None]


def compare_query(
    engine: SearchEngine,
    query: str,
    top_k: int = 5,
) -> ComparisonResult:
    """Run both Keyword Match and TF-IDF on a query and compute overlap & rank shifts."""
    kw_resp = engine.search(query, ranker_name="keyword", top_k=top_k)
    tfidf_resp = engine.search(query, ranker_name="tfidf", top_k=top_k)

    kw_ranks = {res.doc_id: idx + 1 for idx, res in enumerate(kw_resp.results)}
    tfidf_ranks = {res.doc_id: idx + 1 for idx, res in enumerate(tfidf_resp.results)}

    kw_ids = set(kw_ranks.keys())
    tfidf_ids = set(tfidf_ranks.keys())
    union = kw_ids | tfidf_ids
    jaccard = (len(kw_ids & tfidf_ids) / len(union)) if union else 0.0

    # Positive shift means TF-IDF ranked the document higher (smaller rank number) than Keyword Match.
    rank_changes: dict[int, int | None] = {}
    for doc_id in union:
        if doc_id in kw_ranks and doc_id in tfidf_ranks:
            rank_changes[doc_id] = kw_ranks[doc_id] - tfidf_ranks[doc_id]
        else:
            rank_changes[doc_id] = None

    return ComparisonResult(
        query=query,
        keyword_response=kw_resp,
        tfidf_response=tfidf_resp,
        jaccard_overlap=jaccard,
        rank_changes=rank_changes,
    )


def run_scaling_benchmark(
    documents: list[Document],
    queries: list[str],
    sizes: tuple[int, ...] = (50, 100, 250, 500),
    runs: int = 30,
    top_k: int = 5,
) -> list[dict[str, float | int]]:
    """Measure index build time and per-query latency across corpus sizes."""
    total_docs = len(documents)
    if total_docs == 0 or not queries:
        return []

    preprocessor = Preprocessor()
    tokenized_queries = [
        tokens for q in queries if (tokens := preprocessor.tokenize(q))
    ]
    if not tokenized_queries:
        return []

    target_sizes: list[int] = []
    seen: set[int] = set()
    for s in sizes:
        capped = min(s, total_docs)
        if capped > 0 and capped not in seen:
            target_sizes.append(capped)
            seen.add(capped)

    keyword_ranker = KeywordMatchRanker()
    tfidf_ranker = TFIDFRanker()

    rows: list[dict[str, float | int]] = []
    for size in target_sizes:
        subset = documents[:size]

        # Pre-tokenize once for BruteForceRanker so we benchmark search, not regex parsing.
        doc_tokens = {doc.doc_id: preprocessor.tokenize(doc.raw_text) for doc in subset}
        brute_ranker = BruteForceRanker(doc_tokens)

        build_start = time.perf_counter_ns()
        index = InvertedIndex.build(subset, preprocessor)
        build_ms = (time.perf_counter_ns() - build_start) / 1_000_000.0

        # Warm-up pass
        warm_q = tokenized_queries[0]
        brute_ranker.rank(warm_q, index, top_k=top_k)
        keyword_ranker.rank(warm_q, index, top_k=top_k)
        tfidf_ranker.rank(warm_q, index, top_k=top_k)

        query_cycle = [tokenized_queries[i % len(tokenized_queries)] for i in range(runs)]

        t0 = time.perf_counter_ns()
        for q_tokens in query_cycle:
            brute_ranker.rank(q_tokens, index, top_k=top_k)
        brute_ms = ((time.perf_counter_ns() - t0) / runs) / 1_000_000.0

        t0 = time.perf_counter_ns()
        for q_tokens in query_cycle:
            keyword_ranker.rank(q_tokens, index, top_k=top_k)
        keyword_ms = ((time.perf_counter_ns() - t0) / runs) / 1_000_000.0

        t0 = time.perf_counter_ns()
        for q_tokens in query_cycle:
            tfidf_ranker.rank(q_tokens, index, top_k=top_k)
        tfidf_ms = ((time.perf_counter_ns() - t0) / runs) / 1_000_000.0

        speedup = (brute_ms / tfidf_ms) if tfidf_ms > 0.0 else 0.0

        rows.append(
            {
                "documents": size,
                "index_build_ms": round(build_ms, 2),
                "brute_force_ms": round(brute_ms, 4),
                "keyword_ms": round(keyword_ms, 4),
                "tfidf_ms": round(tfidf_ms, 4),
                "speedup": round(speedup, 1),
            }
        )

    return rows
