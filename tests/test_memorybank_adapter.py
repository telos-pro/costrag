"""Unit tests for the MemoryBank baseline adapter (offline, MockLLMClient)."""

from __future__ import annotations

from pathlib import Path

from costrag.backends.base import MockLLMClient
from costrag.baselines.memorybank_adapter import MemoryBank
from costrag.data.types import Conversation, ConvTurn, QAItem
from costrag.instrumentation.attributor import load
from costrag.instrumentation.stage_tag import query_context
from costrag.instrumentation.token_log import TokenLog
from tests.test_rag_baselines import FakeEmbedder

_KNOWN_STAGES = {"metadata", "retrieval", "generator"}


def _conv(n_turns: int, n_sessions: int = 2) -> Conversation:
    turns = [
        ConvTurn(
            speaker="Alice" if i % 2 == 0 else "Bob",
            text=f"turn number {i} about topic {i}",
            session_id=1 + i % n_sessions,
            date_time="1 Jan 2023",
            dia_id=f"d{i}",
        )
        for i in range(n_turns)
    ]
    qa = [QAItem(qa_id="c0_q0", question="what is topic 1?", answer="topic 1")]
    return Conversation(conv_id="c0", turns=turns, qa=qa)


def test_memorybank_ingest_summarizes_per_session(tmp_path: Path):
    """Ingest issues one summary call per session + one global summary,
    all tagged metadata under the __ingest__ bucket."""
    log = TokenLog(tmp_path / "u.jsonl")
    mb = MemoryBank(MockLLMClient(token_log=log), FakeEmbedder())
    mb.ingest(_conv(6, n_sessions=2))
    log.close()
    records = load(tmp_path / "u.jsonl")
    # 2 session summaries + 1 global summary.
    assert len(records) == 3
    assert all(r["stage"] == "metadata" for r in records)
    assert all(r["query_id"] == "__ingest__" for r in records)
    # Memory holds raw turns + 2 session summaries + 1 global summary.
    assert len(mb._memory) == 6 + 2 + 1


def test_memorybank_ingest_and_answer(tmp_path: Path):
    log = TokenLog(tmp_path / "u.jsonl")
    mb = MemoryBank(MockLLMClient(token_log=log), FakeEmbedder())
    mb.ingest(_conv(6))
    with query_context("c0_q0"):
        out = mb.answer("what is topic 1?", "c0_q0")
    log.close()

    assert set(out) == {"answer", "abstained", "retrieved_ids"}
    assert out["abstained"] is False
    assert out["retrieved_ids"]
    records = load(tmp_path / "u.jsonl")
    assert any(r["stage"] == "generator" for r in records)


def test_memorybank_no_stage_escape(tmp_path: Path):
    """Every logged call carries a known MemoryBank stage tag."""
    log = TokenLog(tmp_path / "u.jsonl")
    mb = MemoryBank(MockLLMClient(token_log=log), FakeEmbedder())
    mb.ingest(_conv(6))
    with query_context("c0_q0"):
        mb.answer("what is topic 1?", "c0_q0")
    log.close()
    records = load(tmp_path / "u.jsonl")
    assert len(records) > 0
    assert {r["stage"] for r in records}.issubset(_KNOWN_STAGES)
