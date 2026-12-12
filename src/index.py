"""Hash-map inverted index with smoothed IDF, L2 norms, and JSON serialization."""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

from .loader import Document, DocumentMetadata
from .preprocessor import Preprocessor


class InvertedIndex:
    """In-memory hash-map inverted index with precomputed TF-IDF norms."""

    def __init__(self) -> None:
        self.num_docs: int = 0
        self.doc_store: dict[int, DocumentMetadata] = {}
        self.postings: dict[str, dict[int, int]] = {}
        self.idf_cache: dict[str, float] = {}

    def add_document(self, doc: Document, tokens: list[str]) -> None:
        """Insert a document and its preprocessed tokens into the index."""
        token_count = len(tokens)
        preview = " ".join(doc.raw_text.split())[:220]
        self.doc_store[doc.doc_id] = DocumentMetadata(
            doc_id=doc.doc_id,
            title=doc.title,
            source_path=doc.source_path,
            token_count=token_count,
            tfidf_norm=0.0,
            preview=preview,
        )
        self.num_docs = len(self.doc_store)

        if token_count == 0:
            return

        term_counts = Counter(tokens)
        for term, raw_tf in term_counts.items():
            term_postings = self.postings.get(term)
            if term_postings is None:
                self.postings[term] = {doc.doc_id: raw_tf}
            else:
                term_postings[doc.doc_id] = raw_tf

    def finalize(self) -> None:
        """Compute smoothed IDF values and per-document L2 TF-IDF norms in O(T) time."""
        self.idf_cache.clear()
        n = self.num_docs
        if n == 0:
            return

        norm_sq: dict[int, float] = {doc_id: 0.0 for doc_id in self.doc_store}

        for term, doc_map in self.postings.items():
            df = len(doc_map)
            idf = math.log((n + 1) / (df + 1)) + 1.0
            self.idf_cache[term] = idf

            for doc_id, raw_tf in doc_map.items():
                meta = self.doc_store[doc_id]
                if meta.token_count > 0:
                    tf = raw_tf / meta.token_count
                    weight = tf * idf
                    norm_sq[doc_id] += weight * weight

        for doc_id, sq_sum in norm_sq.items():
            self.doc_store[doc_id].tfidf_norm = math.sqrt(sq_sum)

    @classmethod
    def build(cls, documents: list[Document], preprocessor: Preprocessor) -> InvertedIndex:
        """Build and finalize an InvertedIndex from a list of Documents."""
        index = cls()
        for doc in documents:
            tokens = preprocessor.tokenize(doc.raw_text)
            index.add_document(doc, tokens)
        index.finalize()
        return index

    def save(self, path: str | Path) -> None:
        """Serialize the index to a JSON file."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "num_docs": self.num_docs,
            "doc_store": {
                str(doc_id): {
                    "doc_id": meta.doc_id,
                    "title": meta.title,
                    "source_path": meta.source_path,
                    "token_count": meta.token_count,
                    "tfidf_norm": meta.tfidf_norm,
                    "preview": meta.preview,
                }
                for doc_id, meta in self.doc_store.items()
            },
            "postings": {
                term: {str(doc_id): tf for doc_id, tf in doc_map.items()}
                for term, doc_map in self.postings.items()
            },
            "idf_cache": self.idf_cache,
        }
        out_path.write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> InvertedIndex:
        """Load a previously serialized InvertedIndex from JSON."""
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        index = cls()
        index.num_docs = int(raw["num_docs"])
        index.doc_store = {
            int(doc_id): DocumentMetadata(
                doc_id=int(meta["doc_id"]),
                title=meta["title"],
                source_path=meta["source_path"],
                token_count=int(meta["token_count"]),
                tfidf_norm=float(meta["tfidf_norm"]),
                preview=meta["preview"],
            )
            for doc_id, meta in raw["doc_store"].items()
        }
        index.postings = {
            term: {int(doc_id): int(tf) for doc_id, tf in doc_map.items()}
            for term, doc_map in raw["postings"].items()
        }
        index.idf_cache = {
            term: float(idf) for term, idf in raw["idf_cache"].items()
        }
        return index
