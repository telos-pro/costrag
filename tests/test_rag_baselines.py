"""Unit tests for the plain-RAG baselines (offline, MockLLMClient).

* DenseRAG  (``naive-rag``)  — pure semantic retrieval.
* HybridRAG (``hybrid-rag``) — two-channel retrieval, controller ablation.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from costrag.backends.base import MockLLMClient
from costrag.backends.embedder import Embedder
from costrag.baselines.rag import DenseRAG, HybridRAG
from costrag.data.types import Conversation, ConvTurn, QAItem
from costrag.instrumentation.attributor import load
from costrag.instrumentation.stage_tag import query_context
from costrag.instrumentation.token_log import TokenLog


class FakeEmbedder(Embedder):
    """Deterministic bag-of-tokens embedder — no model, fast, offline."""

    dim = 16

    def embed(self, texts: list[str]) -> list[list[float]]:
        out = []
        for t in texts:
            v = [0.0] * self.dim
            for tok in t.lower().split():
                v[hash(tok) % self.dim] += 1.0
            if not any(v):  # avoid an all-zero vector (cosine / 0)
                v[0] = 1.0
            out.append(v)
        return out


def _conv(n_turns: int) -> Conversation:
    turns = [
        ConvTurn(
            speaker="Alice" if i % 2 == 0 else "Bob",
            text=f"turn number {i} about topic {i}",
            session_id=1,
            date_time="1 Jan 2023",
            dia_id=f"d{i}",
        )
        for i in range(n_turns)
    ]
    qa = [QAItem(qa_id="c0_q0", question="what is topic 1?", answer="topic 1")]
    return Conversation(conv_id="c0", turns=turns, qa=qa)


@pytest.mark.parametrize("cls", [DenseRAG, HybridRAG])
def test_rag_ingest_no_llm_calls(tmp_path: Path, cls):
    """Embed-only ingest must issue zero LLM calls for both RAG baselines."""
    log = TokenLog(tmp_path / "u.jsonl")
    rag = cls(MockLLMClient(token_log=log), FakeEmbedder())
    rag.ingest(_conv(4))
    log.close()
    assert load(tmp_path / "u.jsonl") == []


@pytest.mark.parametrize("cls", [DenseRAG, HybridRAG])
def test_rag_answer_logs_one_generator_call(tmp_path: Path, cls):
    log = TokenLog(tmp_path / "u.jsonl")
    rag = cls(MockLLMClient(token_log=log), FakeEmbedder())
    rag.ingest(_conv(4))
    with query_context("c0_q0"):
        out = rag.answer("what is topic 1?", "c0_q0")
    log.close()

    assert set(out) == {"answer", "abstained", "retrieved_ids"}
    assert out["abstained"] is False
    records = load(tmp_path / "u.jsonl")
    # Retrieval is LLM-free; exactly one generator call is logged.
    assert len(records) == 1
    assert records[0]["stage"] == "generator"
    assert records[0]["query_id"] == "c0_q0"


@pytest.mark.parametrize("cls", [DenseRAG, HybridRAG])
def test_rag_respects_top_k(tmp_path: Path, cls):
    log = TokenLog(tmp_path / "u.jsonl")
    rag = cls(MockLLMClient(token_log=log), FakeEmbedder(), top_k=3)
    rag.ingest(_conv(10))
    with query_context("c0_q0"):
        out = rag.answer("topic 1", "c0_q0")
    log.close()
    assert len(out["retrieved_ids"]) == 3


def test_dense_and_hybrid_have_distinct_names():
    assert DenseRAG.name == "naive-rag"
    assert HybridRAG.name == "hybrid-rag"
