"""QASPER loader (stub). Week 2 implementation."""

from __future__ import annotations

from typing import Iterator


def load_papers(path: str) -> Iterator[tuple[str, str]]:
    raise NotImplementedError("QASPER load_papers — Week 2")


def load_queries(
    path: str,
) -> Iterator[tuple[str, str, str, list[str]]]:
    raise NotImplementedError("QASPER load_queries — Week 2")
