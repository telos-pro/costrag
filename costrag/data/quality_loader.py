"""QuALITY loader (HuggingFace ``emozilla/quality``).

QuALITY is long-document multiple-choice QA. Rows are grouped by article
into one :class:`Document` per article; each :class:`QAItem` keeps the
four options in ``choices`` and the correct option text in ``answer``.

QuALITY is the deliberate boundary case (DESIGN §7.3): single-decisive-
span multiple-choice can regress under conjunctive min-fusion.

NOTE: the HF field names below are best-effort; verify against the live
schema at the first long-document run (skeleton P1, todo 8).
"""

from __future__ import annotations

import hashlib
from typing import Optional

from costrag.data.types import Document, QAItem


def load_quality(
    split: str = "validation",
    limit: Optional[int] = None,
) -> list[Document]:
    """Load QuALITY articles with their multiple-choice QA banks."""
    from datasets import load_dataset

    ds = load_dataset("emozilla/quality", split=split)
    # Collect ALL rows grouped by article first, then truncate — breaking
    # mid-stream would drop QA pairs for already-loaded articles.
    by_doc: dict[str, Document] = {}
    for row in ds:
        article = row["article"]
        # Deterministic fallback doc_id: Python's builtin hash() is salted
        # per process (PYTHONHASHSEED), so ids would differ across runs.
        doc_id = str(
            row.get("article_id")
            or hashlib.sha1(article[:256].encode("utf-8")).hexdigest()[:16]
        )
        if doc_id not in by_doc:
            by_doc[doc_id] = Document(doc_id=doc_id, text=article, qa=[])
        options = list(row["options"])
        # The ``emozilla/quality`` mirror stores ``answer`` 0-indexed: the
        # field takes values {0,1,2,3} across the four options, all roughly
        # equally frequent (verified on the live validation split). A
        # question whose gold index is out of range is dropped — it cannot
        # be scored.
        gold_idx = int(row["answer"])
        if not 0 <= gold_idx < len(options):
            continue
        gold = options[gold_idx]
        by_doc[doc_id].qa.append(
            QAItem(
                qa_id=f"{doc_id}_q{len(by_doc[doc_id].qa)}",
                question=row["question"],
                answer=gold,
                choices=options,
            )
        )
    # Drop articles left with no scorable QA (every gold index was bad).
    docs = [d for d in by_doc.values() if d.qa]
    if limit is not None:
        docs = docs[:limit]
    return docs
