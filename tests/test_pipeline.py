"""Pipeline serialization and deterministic ranking tests."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.engine import SearchEngine
from src.index import InvertedIndex
from src.loader import CorpusLoader
from src.preprocessor import Preprocessor


class TestPipelineSerialization(unittest.TestCase):
    def test_save_load_preserves_exact_rankings(self) -> None:
        docs = CorpusLoader.load_directory("data/raw")
        self.assertGreaterEqual(len(docs), 100)

        preprocessor = Preprocessor()
        original_index = InvertedIndex.build(docs, preprocessor)

        with tempfile.TemporaryDirectory() as tmpdir:
            index_path = Path(tmpdir) / "index.json"
            original_index.save(index_path)
            reloaded_index = InvertedIndex.load(index_path)

        orig_engine = SearchEngine(original_index, preprocessor, docs)
        reloaded_engine = SearchEngine(reloaded_index, preprocessor, docs)

        test_queries = [
            "space telescope launch",
            "neural network training",
            "central bank interest rates",
            "olympic marathon world record",
        ]
        for query in test_queries:
            for ranker_name in ("keyword", "tfidf"):
                r1 = orig_engine.search(query, ranker_name=ranker_name, top_k=5)
                r2 = reloaded_engine.search(query, ranker_name=ranker_name, top_k=5)
                self.assertEqual(
                    [(x.doc_id, round(x.score, 8)) for x in r1.results],
                    [(x.doc_id, round(x.score, 8)) for x in r2.results],
                )


if __name__ == "__main__":
    unittest.main()
