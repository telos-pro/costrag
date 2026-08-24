"""Unit tests for the A-MEM adapter (offline, MockLLMClient).

A-MEM's own retriever loads a real SentenceTransformer (all-MiniLM-L6-v2,
cached); no network and no LLM API are used — every completion is served
by ``MockLLMClient``.
"""

from __future__ import annotations

from pathlib import Path

from costrag.backends.base import MockLLMClient
from costrag.baselines.amem_adapter import AMem, _InstrumentedAMemController
from costrag.data.types import Conversation, ConvTurn, QAItem
from costrag.instrumentation.attributor import load
from costrag.instrumentation.stage_tag import query_context
from costrag.instrumentation.token_log import TokenLog

_KNOWN_STAGES = {"metadata", "retrieval", "generator"}


def test_amem_vendored_imports():
    """Regression guard for the `from ast import Str` Python-3.12+ fix."""
    import costrag.baselines._amem_vendored as v

    assert v.AgenticMemorySystem is not None
    assert v.MemoryNote is not None


def _conv(n_turns: int) -> Conversation:
    turns = [
        ConvTurn(
            speaker="Alice" if i % 2 == 0 else "Bob",
            text=f"turn {i} discusses topic {i}",
            session_id=1,
            date_time="1 Jan 2023",
            dia_id=f"d{i}",
        )
        for i in range(n_turns)
    ]
    qa = [QAItem(qa_id="c0_q0", question="what is topic 1?", answer="topic 1")]
    return Conversation(conv_id="c0", turns=turns, qa=qa)


def test_instrumented_controller_routes_calls(tmp_path: Path):
    """A-MEM completions land in the TokenLog under the metadata stage."""
    log = TokenLog(tmp_path / "u.jsonl")
    ctrl = _InstrumentedAMemController(MockLLMClient(token_log=log))
    with query_context("q"):
        ctrl.get_completion("analyze this", {"type": "json_object"})
    log.close()
    records = load(tmp_path / "u.jsonl")
    assert len(records) == 1
    assert records[0]["stage"] == "metadata"


def test_amem_ingest_and_answer(tmp_path: Path):
    log = TokenLog(tmp_path / "u.jsonl")
    amem = AMem(MockLLMClient(token_log=log))
    amem.ingest(_conv(2))
    with query_context("c0_q0"):
        out = amem.answer("what is topic 1?", "c0_q0")
    log.close()

    assert set(out) == {"answer", "abstained", "retrieved_ids"}
    records = load(tmp_path / "u.jsonl")
    assert any(r["stage"] == "generator" for r in records)


def test_amem_no_sdk_escape(tmp_path: Path):
    """Every logged call has a known stage — nothing bypassed the client."""
    log = TokenLog(tmp_path / "u.jsonl")
    amem = AMem(MockLLMClient(token_log=log))
    amem.ingest(_conv(2))
    with query_context("c0_q0"):
        amem.answer("what is topic 1?", "c0_q0")
    log.close()
    records = load(tmp_path / "u.jsonl")
    assert len(records) > 0
    assert {r["stage"] for r in records}.issubset(_KNOWN_STAGES)
