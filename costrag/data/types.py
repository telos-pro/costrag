"""Shared dataset types for CostRAG loaders.

Two scenarios, two container types:

* **Long-conversation** (LoCoMo) → :class:`Conversation` (ordered turns + QA bank).
* **Long-document** (NarrativeQA / QASPER / QuALITY) → :class:`Document`.

Both carry a list of :class:`QAItem`. ``QAItem.references`` holds *all*
acceptable gold strings (deterministic metrics take the max over them);
``QAItem.answer`` is the single canonical gold used for display and the
LLM judge.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class QAItem:
    """One question and its gold answer(s)."""

    qa_id: str
    question: str
    answer: str
    references: list[str] = field(default_factory=list)
    category: int = 0  # LoCoMo: 1-5; long-document: 0
    choices: Optional[list[str]] = None  # multiple-choice (QuALITY)
    evidence: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.references:
            self.references = [self.answer] if self.answer else []


@dataclass
class ConvTurn:
    """One conversation turn (LoCoMo)."""

    speaker: str
    text: str
    session_id: int
    date_time: str
    dia_id: str

    def memory_text(self) -> str:
        """Turn text as ingested into the memory store (date + speaker visible)."""
        return f"[{self.date_time}] {self.speaker}: {self.text}"


@dataclass
class Conversation:
    """A LoCoMo conversation: ordered turns plus its QA bank."""

    conv_id: str
    turns: list[ConvTurn]
    qa: list[QAItem]


@dataclass
class Document:
    """A long document (NarrativeQA / QASPER / QuALITY) plus its QA bank."""

    doc_id: str
    text: str
    qa: list[QAItem]
