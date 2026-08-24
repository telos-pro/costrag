"""MemoryAgentBench EventQA / FactConsolidation loader.

Each parquet row is kept as one independent history.  Its context is split
into bounded notes for the conversation-memory index; questions from the row
remain grouped under that history for clustered evaluation.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Iterable

from costrag.data.types import Conversation, ConvTurn, QAItem


_DEFAULT_DIR = Path(__file__).resolve().parents[2] / "data" / "memoryagentbench"
_FILES = ("Accurate_Retrieval.parquet", "Conflict_Resolution.parquet")
_DEFAULT_SOURCE_PREFIXES = ("eventqa_", "factconsolidation_")


def _chunk_text(text: str, max_chars: int) -> list[str]:
    """Split at a nearby newline/space without dropping context."""
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        if end < len(text):
            cut = max(text.rfind("\n", start, end), text.rfind(" ", start, end))
            if cut >= start + max_chars // 2:
                end = cut + 1
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start = end
    return chunks


def _rows_to_conversations(
    rows: Iterable[dict],
    *,
    source_prefixes: tuple[str, ...],
    chunk_chars: int,
) -> list[Conversation]:
    counts: Counter[str] = Counter()
    conversations: list[Conversation] = []
    for row in rows:
        metadata = row.get("metadata") or {}
        source = str(metadata.get("source") or "unknown")
        if not source.startswith(source_prefixes):
            continue
        ordinal = counts[source]
        counts[source] += 1
        conv_id = f"mab_{source}_{ordinal:02d}"
        turns = [
            ConvTurn(
                speaker="context",
                text=chunk,
                session_id=i,
                date_time="",
                dia_id=f"{conv_id}_t{i}",
            )
            for i, chunk in enumerate(_chunk_text(str(row.get("context") or ""), chunk_chars))
        ]
        questions = list(row.get("questions") or [])
        answers = list(row.get("answers") or [])
        qa_ids = list(metadata.get("qa_pair_ids") or [])
        if len(questions) != len(answers):
            raise ValueError(f"{source}: {len(questions)} questions != {len(answers)} answers")
        qa = []
        for i, (question, answer_values) in enumerate(zip(questions, answers)):
            references = [str(a) for a in (answer_values or []) if a is not None]
            raw_qa_id = str(qa_ids[i]) if i < len(qa_ids) else f"q{i}"
            qa.append(
                QAItem(
                    # Official ids repeat across histories of the same source.
                    qa_id=f"{conv_id}_{raw_qa_id}",
                    question=str(question),
                    answer=references[0] if references else "",
                    references=references,
                )
            )
        conversations.append(Conversation(conv_id=conv_id, turns=turns, qa=qa))
    return conversations


def load_memoryagentbench(
    data_dir: str | Path | None = None,
    *,
    source_prefixes: tuple[str, ...] = _DEFAULT_SOURCE_PREFIXES,
    chunk_chars: int = 1800,
) -> list[Conversation]:
    """Load official MemoryAgentBench parquet files from a local directory."""
    import pyarrow.parquet as pq

    root = Path(data_dir) if data_dir else _DEFAULT_DIR
    paths = [root / name for name in _FILES]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("MemoryAgentBench parquet file(s) missing: " + ", ".join(missing))
    rows = (row for path in paths for row in pq.read_table(path).to_pylist())
    return _rows_to_conversations(
        rows, source_prefixes=source_prefixes, chunk_chars=chunk_chars
    )
