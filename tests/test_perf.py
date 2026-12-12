"""Query latency (<5 ms) and inverted index speedup tests."""

from __future__ import annotations

import time
import unittest
from pathlib import Path

from src.index import InvertedIndex
from src.loader import CorpusLoader
from src.preprocessor import Preprocessor
from src.rankers import BruteForceRanker, TFIDFRanker


class TestPerformance(unittest.TestCase):
    def test_tfidf_latency_under_5ms_and_faster_than_bruteforce(self) -> None:
        docs = CorpusLoader.load_directory("data/raw")
        self.assertGreaterEqual(len(docs), 150)

        preprocessor = Preprocessor()
        index = InvertedIndex.build(docs, preprocessor)
        doc_tokens = {doc.doc_id: preprocessor.tokenize(doc.raw_text) for doc in docs}

        tfidf_ranker = TFIDFRanker()
        brute_ranker = BruteForceRanker(doc_tokens)

        queries_path = Path("data/queries.txt")
        queries = [
            line.strip()
            for line in queries_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        tokenized_queries = [preprocessor.tokenize(q) for q in queries]

        # Warm-up
        tfidf_ranker.rank(tokenized_queries[0], index, top_k=5)
        brute_ranker.rank(tokenized_queries[0], index, top_k=5)

        runs = 30
        cycle = [tokenized_queries[i % len(tokenized_queries)] for i in range(runs)]

        t0 = time.perf_counter_ns()
        for q_tokens in cycle:
            tfidf_ranker.rank(q_tokens, index, top_k=5)
        tfidf_avg_ms = ((time.perf_counter_ns() - t0) / runs) / 1_000_000.0

        t0 = time.perf_counter_ns()
        for q_tokens in cycle:
            brute_ranker.rank(q_tokens, index, top_k=5)
        brute_avg_ms = ((time.perf_counter_ns() - t0) / runs) / 1_000_000.0

        self.assertLess(tfidf_avg_ms, 5.0)
        self.assertLess(tfidf_avg_ms, brute_avg_ms)


if __name__ == "__main__":
    unittest.main()
