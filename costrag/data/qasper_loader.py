"""QASPER loader (HuggingFace ``allenai/qasper``).

QASPER is information-seeking QA over NLP papers. Each row is one paper:
title + abstract + full text (sections of paragraphs) + a QA bank. The
RAPTOR tree is built on the concatenated paper text.

QASPER answers come in four forms — extractive spans, free-form text,
yes/no, or unanswerable; all forms are normalized to gold strings.

NOTE: the HF field names below are best-effort; verify against the live
schema at the first long-document run (skeleton P1, todo 8).
"""

from __future__ import annotations

from typing import Optional

from costrag.data.types import Document, QAItem


def _join_paras(paras) -> str:
    """Join a section's paragraphs to text, tolerating nested lists.

    QASPER's HF schema gives ``paragraphs`` as a list[str] in some
    versions and list[list[str]] in others; flatten either to a string.
    """
    if isinstance(paras, str):
        return paras
    parts: list[str] = []
    for p in paras or []:
        if isinstance(p, str):
            parts.append(p)
        elif isinstance(p, (list, tuple)):
            parts.append(" ".join(str(x) for x in p))
        else:
            parts.append(str(p))
    return "\n".join(parts)


def _answer_strings(answer_block: dict) -> list[str]:
    """Normalize one QASPER answer annotation set to gold strings."""
    golds: list[str] = []
    for a in answer_block.get("answer", []):
        if a.get("free_form_answer"):
            golds.append(a["free_form_answer"])
        elif a.get("extractive_spans"):
            golds.append(" ".join(a["extractive_spans"]))
        elif a.get("yes_no") is not None:
            golds.append("Yes" if a["yes_no"] else "No")
        elif a.get("unanswerable"):
            golds.append("Unanswerable")
    return [g for g in golds if g]


def load_qasper(
    split: str = "test",
    limit: Optional[int] = None,
) -> list[Document]:
    """Load QASPER papers with their QA banks."""
    from datasets import load_dataset

    ds = load_dataset("allenai/qasper", split=split)
    docs: list[Document] = []
    for i, row in enumerate(ds):
        if limit is not None and i >= limit:
            break
        full = row["full_text"]
        names = full.get("section_name") or []
        para_groups = full.get("paragraphs") or []
        if len(names) != len(para_groups):
            # Schema drift: pad the shorter side rather than silently
            # truncating trailing sections (zip would drop them).
            n = max(len(names), len(para_groups))
            names = list(names) + [""] * (n - len(names))
            para_groups = list(para_groups) + [[]] * (n - len(para_groups))
        sections = [
            (name or "") + "\n" + _join_paras(paras)
            for name, paras in zip(names, para_groups)
        ]
        text = "\n\n".join(
            [row.get("title", ""), row.get("abstract", ""), *sections]
        )
        qas = row["qas"]
        qa: list[QAItem] = []
        for j, (question, answer_block) in enumerate(
            zip(qas["question"], qas["answers"])
        ):
            golds = _answer_strings(answer_block)
            qa.append(
                QAItem(
                    qa_id=f"{row['id']}_q{j}",
                    question=question,
                    answer=golds[0] if golds else "",
                    references=golds,
                )
            )
        docs.append(Document(doc_id=row["id"], text=text, qa=qa))
    return docs
