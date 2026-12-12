"""Hand-calculated 3-document math verification and edge-case unit tests."""

from __future__ import annotations

import math
import unittest

from src.engine import SearchEngine
from src.index import InvertedIndex
from src.loader import Document
from src.preprocessor import Preprocessor
from src.rankers import KeywordMatchRanker, TFIDFRanker


class TestCoreMathAndEdgeCases(unittest.TestCase):
    def setUp(self) -> None:
        self.preprocessor = Preprocessor(remove_stopwords=True)
        self.docs = [
            Document(doc_id=0, title="Doc Zero", source_path="d0.txt", raw_text="alpha beta alpha"),
            Document(doc_id=1, title="Doc One", source_path="d1.txt", raw_text="beta gamma"),
            Document(doc_id=2, title="Doc Two", source_path="d2.txt", raw_text="alpha delta"),
        ]
        self.index = InvertedIndex.build(self.docs, self.preprocessor)

    def test_postings_and_smoothed_idf(self) -> None:
        self.assertEqual(self.index.num_docs, 3)
        self.assertEqual(self.index.postings["alpha"], {0: 2, 2: 1})
        self.assertEqual(self.index.postings["beta"], {0: 1, 1: 1})
        self.assertEqual(self.index.postings["gamma"], {1: 1})
        self.assertEqual(self.index.postings["delta"], {2: 1})

        expected_idf_alpha = math.log((3 + 1) / (2 + 1)) + 1.0
        expected_idf_gamma = math.log((3 + 1) / (1 + 1)) + 1.0
        self.assertAlmostEqual(self.index.idf_cache["alpha"], expected_idf_alpha, delta=1e-4)
        self.assertAlmostEqual(self.index.idf_cache["gamma"], expected_idf_gamma, delta=1e-4)

    def test_keyword_match_and_tfidf_hand_calculated(self) -> None:
        query_tokens = self.preprocessor.tokenize("alpha gamma")

        kw_results = KeywordMatchRanker().rank(query_tokens, self.index, top_k=5)
        self.assertEqual(kw_results, [(0, 2.0), (1, 1.0), (2, 1.0)])

        tfidf_results = TFIDFRanker().rank(query_tokens, self.index, top_k=5)
        self.assertEqual([doc_id for doc_id, _ in tfidf_results], [1, 0, 2])

        idf_a = math.log(4 / 3) + 1.0
        idf_g = math.log(4 / 2) + 1.0
        wq_a = 0.5 * idf_a
        wq_g = 0.5 * idf_g
        q_norm = math.sqrt(wq_a**2 + wq_g**2)

        norm_0 = math.sqrt(((2 / 3) * idf_a) ** 2 + ((1 / 3) * idf_a) ** 2)
        norm_1 = math.sqrt((0.5 * idf_a) ** 2 + (0.5 * idf_g) ** 2)
        norm_2 = norm_1

        expected_1 = (wq_g * (0.5 * idf_g)) / (q_norm * norm_1)
        expected_0 = (wq_a * ((2 / 3) * idf_a)) / (q_norm * norm_0)
        expected_2 = (wq_a * (0.5 * idf_a)) / (q_norm * norm_2)

        scores = dict(tfidf_results)
        self.assertAlmostEqual(scores[1], expected_1, delta=1e-4)
        self.assertAlmostEqual(scores[0], expected_0, delta=1e-4)
        self.assertAlmostEqual(scores[2], expected_2, delta=1e-4)

    def test_edge_cases(self) -> None:
        engine = SearchEngine(self.index, self.preprocessor, self.docs)

        for bad_query in ["", "   ", "the and of in", "!!! ??? ---", "nonexistenttermxyz"]:
            resp_kw = engine.search(bad_query, ranker_name="keyword", top_k=5)
            resp_tf = engine.search(bad_query, ranker_name="tfidf", top_k=5)
            self.assertEqual(resp_kw.results, [])
            self.assertEqual(resp_tf.results, [])

    def test_single_document_corpus(self) -> None:
        single = [Document(doc_id=0, title="Only", source_path="only.txt", raw_text="solar panel energy")]
        idx = InvertedIndex.build(single, self.preprocessor)
        engine = SearchEngine(idx, self.preprocessor, single)
        resp = engine.search("solar", ranker_name="tfidf", top_k=5)
        self.assertEqual(len(resp.results), 1)
        self.assertEqual(resp.results[0].doc_id, 0)
        self.assertGreater(resp.results[0].score, 0.0)

    def test_deterministic_tie_breaking_by_ascending_doc_id(self) -> None:
        tied_docs = [
            Document(doc_id=5, title="Five", source_path="5.txt", raw_text="rocket launch"),
            Document(doc_id=2, title="Two", source_path="2.txt", raw_text="rocket launch"),
            Document(doc_id=9, title="Nine", source_path="9.txt", raw_text="rocket launch"),
        ]
        idx = InvertedIndex.build(tied_docs, self.preprocessor)
        tokens = self.preprocessor.tokenize("rocket")

        kw = KeywordMatchRanker().rank(tokens, idx, top_k=3)
        tf = TFIDFRanker().rank(tokens, idx, top_k=3)
        self.assertEqual([d for d, _ in kw], [2, 5, 9])
        self.assertEqual([d for d, _ in tf], [2, 5, 9])


if __name__ == "__main__":
    unittest.main()
