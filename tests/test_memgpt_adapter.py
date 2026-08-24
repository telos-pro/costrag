"""Unit tests for the MemGPT baseline adapter (offline, MockLLMClient)."""

from __future__ import annotations

from pathlib import Path

from costrag.backends.base import MockLLMClient
from costrag.baselines.memgpt_adapter import MemGPT
from costrag.data.types import Conversation, ConvTurn, QAItem
from costrag.instrumentation.attributor import load
from costrag.instrumentation.stage_tag import query_context
from costrag.instrumentation.token_log import TokenLog
from tests.test_rag_baselines import FakeEmbedder

_KNOWN_STAGES = {"planner", "generator"}


def _conv(n_turns: int) -> Conversation:
    turns = [
        ConvTurn(
            speaker="Alice" if i % 2 == 0 else "Bob",
            text=f"turn number {i} about topic {i}",
            session_id=1 + i // 3,
            date_time="1 Jan 2023",
            dia_id=f"d{i}",
        )
        for i in range(n_turns)
    ]
    qa = [QAItem(qa_id="c0_q0", question="what is topic 1?", answer="topic 1")]
    return Conversation(conv_id="c0", turns=turns, qa=qa)


def test_memgpt_ingest_is_llm_free(tmp_path: Path):
    """Archival insert is mechanical — ingest issues no LLM calls."""
    log = TokenLog(tmp_path / "u.jsonl")
    mg = MemGPT(MockLLMClient(token_log=log), FakeEmbedder())
    mg.ingest(_conv(6))
    log.close()
    assert load(tmp_path / "u.jsonl") == []
    assert len(mg._archive) == 6


def test_memgpt_ingest_and_answer(tmp_path: Path):
    log = TokenLog(tmp_path / "u.jsonl")
    mg = MemGPT(MockLLMClient(token_log=log), FakeEmbedder())
    mg.ingest(_conv(6))
    with query_context("c0_q0"):
        out = mg.answer("what is topic 1?", "c0_q0")
    log.close()

    assert set(out) == {"answer", "abstained", "retrieved_ids"}
    assert out["abstained"] is False
    assert out["retrieved_ids"]  # fallback search guarantees evidence
    records = load(tmp_path / "u.jsonl")
    assert any(r["stage"] == "generator" for r in records)


def test_memgpt_no_stage_escape(tmp_path: Path):
    """Every logged call carries a known MemGPT stage tag."""
    log = TokenLog(tmp_path / "u.jsonl")
    mg = MemGPT(MockLLMClient(token_log=log), FakeEmbedder())
    mg.ingest(_conv(6))
    with query_context("c0_q0"):
        mg.answer("what is topic 1?", "c0_q0")
    log.close()
    records = load(tmp_path / "u.jsonl")
    assert len(records) > 0
    assert {r["stage"] for r in records}.issubset(_KNOWN_STAGES)


def test_memgpt_parse_decision_robustness():
    assert MemGPT._parse_decision('{"action": "search", "query": "x"}')["action"] == "search"
    assert MemGPT._parse_decision('{"action": "answer"}')["action"] == "answer"
    # Malformed / unexpected → default to answering.
    assert MemGPT._parse_decision("not json")["action"] == "answer"
    assert MemGPT._parse_decision('{"action": "bogus"}')["action"] == "answer"
