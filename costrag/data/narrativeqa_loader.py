"""NarrativeQA loader (HuggingFace ``deepmind/narrativeqa``).

Each HF row carries one full story plus one question; rows are grouped by
story into one :class:`Document` per narrative with its QA bank. The
RAPTOR tree is built on the full story text.

NOTE: the HF field names below are best-effort; verify against the live
schema at the first long-document run (skeleton P1, todo 8).
"""

from __future__ import annotations

from typing import Optional

from costrag.data.types import Document, QAItem


def load_narrativeqa(
    split: str = "test",
    limit: Optional[int] = None,
) -> list[Document]:
    """Load NarrativeQA stories with their QA banks.

    Parameters
    ----------
    split : HF split (``train`` / ``validation`` / ``test``).
    limit : Optional cap on the number of distinct stories.
    """
    from datasets import load_dataset

    ds = load_dataset("deepmind/narrativeqa", split=split)
    by_doc: dict[str, Document] = {}
    for i, row in enumerate(ds):
        doc = row["document"]
        doc_id = doc["id"]
        if doc_id not in by_doc:
            if limit is not None and len(by_doc) >= limit:
                break
            text = doc.get("text") or doc.get("summary", {}).get("text", "")
            by_doc[doc_id] = Document(doc_id=doc_id, text=text, qa=[])
        answers = [a["text"] for a in row.get("answers", []) if a.get("text")]
        by_doc[doc_id].qa.append(
            QAItem(
                qa_id=f"{doc_id}_q{i}",
                question=row["question"]["text"],
                answer=answers[0] if answers else "",
                references=answers,
            )
        )
    return list(by_doc.values())
