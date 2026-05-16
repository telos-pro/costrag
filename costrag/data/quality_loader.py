"""QuALITY loader (stub). Week 2 implementation.

QuALITY is long-document multi-choice. The paper's QuALITY experiments
are the boundary case where Hybrid RAPTOR underperforms RAPTOR — this
loader retains the same 200-sample protocol used in the original paper.
"""

from __future__ import annotations

from typing import Iterator


def load_documents(path: str) -> Iterator[tuple[str, str]]:
    raise NotImplementedError("QuALITY load_documents — Week 2")


def load_queries(
    path: str,
    n_sample: int = 200,
) -> Iterator[tuple[str, str, str, list[str], int]]:
    """Yield ``(query_id, doc_id, question, choices, gold_choice_idx)``."""
    raise NotImplementedError("QuALITY load_queries — Week 2")
