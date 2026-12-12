"""Corpus ingestion and document data models."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class Document:
    """Represents a raw document loaded from disk."""

    doc_id: int
    title: str
    source_path: str
    raw_text: str


@dataclass(slots=True)
class DocumentMetadata:
    """Compact per-document metadata stored inside the inverted index."""

    doc_id: int
    title: str
    source_path: str
    token_count: int
    tfidf_norm: float
    preview: str


class CorpusLoader:
    """Loads `.txt` documents from a directory in deterministic filename order."""

    @staticmethod
    def load_directory(path: str | Path) -> list[Document]:
        """Load `.txt` files sorted by filename and assign sequential `doc_id`s."""
        directory = Path(path)
        if not directory.exists() or not directory.is_dir():
            return []

        documents: list[Document] = []
        txt_files = sorted(
            (p for p in directory.iterdir() if p.is_file() and p.suffix.lower() == ".txt"),
            key=lambda p: p.name,
        )

        doc_id = 0
        for file_path in txt_files:
            try:
                raw_text = file_path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue

            stripped = raw_text.strip()
            if not stripped:
                continue

            title = CorpusLoader._extract_title(stripped, file_path.stem)
            documents.append(
                Document(
                    doc_id=doc_id,
                    title=title,
                    source_path=str(file_path),
                    raw_text=raw_text,
                )
            )
            doc_id += 1

        return documents

    @staticmethod
    def _extract_title(text: str, fallback_stem: str) -> str:
        """Extract title from the first non-empty line, falling back to filename stem."""
        for line in text.splitlines():
            candidate = line.strip()
            if candidate:
                return candidate[:140]
        return fallback_stem.replace("_", " ").strip() or "Untitled"
