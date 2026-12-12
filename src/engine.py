"""SearchEngine facade, snippet highlighter, and nanosecond query timer."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from pathlib import Path

from .index import InvertedIndex
from .loader import Document
from .preprocessor import Preprocessor
from .rankers import BaseRanker, KeywordMatchRanker, TFIDFRanker


@dataclass(slots=True)
class SearchResult:
    """Single ranked search result returned to the UI or caller."""

    doc_id: int
    title: str
    score: float
    snippet: str
    matched_terms: list[str]
    full_text: str


@dataclass(slots=True)
class SearchResponse:
    """Complete search response including timing and candidate statistics."""

    query: str
    ranker_name: str
    results: list[SearchResult]
    elapsed_ms: float
    total_candidates: int


class SearchEngine:
    """Facade coordinating preprocessing, ranking, timing, and snippet generation."""

    def __init__(
        self,
        index: InvertedIndex,
        preprocessor: Preprocessor | None = None,
        documents: list[Document] | dict[int, Document] | None = None,
        rankers: dict[str, BaseRanker] | None = None,
    ) -> None:
        self.index = index
        self.preprocessor = preprocessor or Preprocessor()
        if documents is None:
            self._doc_texts: dict[int, str] = {}
        elif isinstance(documents, dict):
            self._doc_texts = {doc_id: doc.raw_text for doc_id, doc in documents.items()}
        else:
            self._doc_texts = {doc.doc_id: doc.raw_text for doc in documents}

        default_rankers: dict[str, BaseRanker] = {
            "keyword": KeywordMatchRanker(),
            "tfidf": TFIDFRanker(),
        }
        self._rankers = default_rankers if rankers is None else rankers

    def _get_ranker(self, ranker_name: str) -> BaseRanker:
        key = ranker_name.strip().lower()
        if key in self._rankers:
            return self._rankers[key]
        if key in ("keyword match", "simple keyword match"):
            return self._rankers["keyword"]
        if key in ("tf-idf", "tfidf"):
            return self._rankers["tfidf"]
        raise ValueError(f"Unknown ranker: {ranker_name!r}")

    def _get_full_text(self, doc_id: int) -> str:
        cached = self._doc_texts.get(doc_id)
        if cached is not None:
            return cached
        meta = self.index.doc_store.get(doc_id)
        if meta is None:
            return ""
        path = Path(meta.source_path)
        if path.is_file():
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
                self._doc_texts[doc_id] = text
                return text
            except OSError:
                pass
        return meta.preview

    def search(self, query: str, ranker_name: str = "tfidf", top_k: int = 5) -> SearchResponse:
        """Execute a timed search query and return formatted results."""
        ranker = self._get_ranker(ranker_name)
        start_ns = time.perf_counter_ns()

        query_tokens = self.preprocessor.tokenize(query)
        if not query_tokens:
            elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
            return SearchResponse(
                query=query,
                ranker_name=ranker.name(),
                results=[],
                elapsed_ms=elapsed_ms,
                total_candidates=0,
            )

        unique_terms = list(dict.fromkeys(query_tokens))
        candidate_ids: set[int] = set()
        for term in unique_terms:
            postings = self.index.postings.get(term)
            if postings:
                candidate_ids.update(postings.keys())

        if not candidate_ids:
            elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
            return SearchResponse(
                query=query,
                ranker_name=ranker.name(),
                results=[],
                elapsed_ms=elapsed_ms,
                total_candidates=0,
            )

        ranked = ranker.rank(query_tokens, self.index, top_k=top_k)
        elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0

        results: list[SearchResult] = []
        for doc_id, score in ranked:
            meta = self.index.doc_store[doc_id]
            full_text = self._get_full_text(doc_id)
            matched_terms = [
                term
                for term in unique_terms
                if doc_id in self.index.postings.get(term, {})
            ]
            snippet = self._build_snippet(full_text, matched_terms)
            results.append(
                SearchResult(
                    doc_id=doc_id,
                    title=meta.title,
                    score=score,
                    snippet=snippet,
                    matched_terms=matched_terms,
                    full_text=full_text,
                )
            )

        return SearchResponse(
            query=query,
            ranker_name=ranker.name(),
            results=results,
            elapsed_ms=elapsed_ms,
            total_candidates=len(candidate_ids),
        )

    @staticmethod
    def _build_snippet(text: str, matched_terms: list[str], max_len: int = 180) -> str:
        """Build a ~180-char snippet centered on the first matched term with bold highlights."""
        clean = " ".join(text.split())
        if not clean:
            return ""

        if not matched_terms:
            return clean[:max_len] + ("..." if len(clean) > max_len else "")

        pattern = re.compile(
            r"\b(" + "|".join(re.escape(t) for t in matched_terms) + r")\b",
            re.IGNORECASE,
        )
        first_match = pattern.search(clean)
        if first_match is None:
            snippet = clean[:max_len]
            if len(clean) > max_len:
                snippet = snippet.rsplit(" ", 1)[0] + "..."
            return snippet

        center = first_match.start()
        half = max_len // 2
        start = max(0, center - half)
        end = min(len(clean), start + max_len)
        if end - start < max_len and start > 0:
            start = max(0, end - max_len)

        if start > 0:
            space_idx = clean.find(" ", start)
            if space_idx != -1 and space_idx < center:
                start = space_idx + 1
        if end < len(clean):
            space_idx = clean.rfind(" ", center, end)
            if space_idx != -1 and space_idx > start:
                end = space_idx

        window = clean[start:end].strip()
        highlighted = pattern.sub(r"**\1**", window)

        prefix = "..." if start > 0 else ""
        suffix = "..." if end < len(clean) else ""
        return f"{prefix}{highlighted}{suffix}"
