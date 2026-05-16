"""NarrativeQA loader (stub). Week 2 implementation."""

from __future__ import annotations

from typing import Iterator


def load_documents(path: str) -> Iterator[tuple[str, str]]:
    """Yield ``(doc_id, full_text)`` for tree building."""
    raise NotImplementedError("NarrativeQA load_documents — Week 2")


def load_queries(
    path: str,
) -> Iterator[tuple[str, str, str, list[str]]]:
    """Yield ``(query_id, doc_id, query_text, gold_answers)``."""
    raise NotImplementedError("NarrativeQA load_queries — Week 2")
