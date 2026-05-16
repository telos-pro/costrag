"""Unit tests for Access-Driven Materialization (ADM)."""

from __future__ import annotations

import pytest

from costrag.core.lifecycle import MaterializationScheduler
from costrag.core.types import MemoryNote, NodeState, TreeNode
from costrag.instrumentation.token_log import TokenLog


class _FakeLLM:
    """Tiny LLM stub for lifecycle tests, no real cost-log dependency."""

    def __init__(self):
        self.calls = {"qgen": 0, "judge": 0, "embed": 0}

    def generate_questions(self, text: str, n: int = 5) -> list[str]:
        self.calls["qgen"] += 1
        return [f"Q{i}?" for i in range(n)]

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        self.calls["embed"] += 1
        return [[0.0, 0.0, 0.0] for _ in texts]

    def judge_links(self, text: str, cand_texts: list[str]) -> dict[str, str]:
        self.calls["judge"] += 1
        return {str(i): "elaborates" for i in range(len(cand_texts))}


@pytest.fixture
def llm() -> _FakeLLM:
    return _FakeLLM()


@pytest.fixture
def scheduler(llm) -> MaterializationScheduler:
    return MaterializationScheduler(llm=llm, k_mat=2)


def _node(node_id: str = "n0") -> TreeNode:
    return TreeNode(id=node_id, text="hello", embedding=[0.0],
                    keywords=["hello"], level=0)


def _note(note_id: str = "m0") -> MemoryNote:
    return MemoryNote(id=note_id, text="hello", time=0.0,
                      embedding=[0.0], keywords=["hello"],
                      candidates=["m1", "m2"])


class TestTreeNodeMaterialization:
    def test_first_hit_does_not_materialize(self, scheduler, llm):
        n = _node()
        materialized = scheduler.on_hit(n)
        assert not materialized
        assert n.state == NodeState.LIGHTWEIGHT
        assert n.hit_count == 1
        assert llm.calls["qgen"] == 0

    def test_threshold_hit_materializes(self, scheduler, llm):
        n = _node()
        scheduler.on_hit(n)
        materialized = scheduler.on_hit(n)
        assert materialized
        assert n.state == NodeState.MATERIALIZED
        assert n.questions is not None
        assert len(n.questions) == 5
        assert llm.calls["qgen"] == 1

    def test_subsequent_hits_no_op(self, scheduler, llm):
        n = _node()
        scheduler.on_hit(n)
        scheduler.on_hit(n)
        assert llm.calls["qgen"] == 1
        for _ in range(5):
            assert not scheduler.on_hit(n)
        # No further LLM calls
        assert llm.calls["qgen"] == 1

    def test_disable_questions_blocks_materialization(self, llm):
        sched = MaterializationScheduler(llm=llm, k_mat=2, enable_questions=False)
        n = _node()
        for _ in range(5):
            sched.on_hit(n)
        # Channel globally disabled → no materialization ever
        assert n.state == NodeState.LIGHTWEIGHT
        assert llm.calls["qgen"] == 0


class TestNoteLinkMaterialization:
    def test_first_depth_materializes(self, scheduler, llm):
        note = _note()
        # Use a simple text lookup that just returns the candidate ID
        materialized = scheduler.on_read_depth(note, candidate_text_lookup=lambda c: c)
        assert materialized
        assert note.links is not None
        assert llm.calls["judge"] == 1

    def test_subsequent_depth_no_op(self, scheduler, llm):
        note = _note()
        scheduler.on_read_depth(note, candidate_text_lookup=lambda c: c)
        scheduler.on_read_depth(note, candidate_text_lookup=lambda c: c)
        # Only first triggers; links cached
        assert llm.calls["judge"] == 1

    def test_disable_links(self, llm):
        sched = MaterializationScheduler(llm=llm, k_mat=2, enable_links=False)
        note = _note()
        assert not sched.on_read_depth(note, candidate_text_lookup=lambda c: c)
        assert note.links is None


class TestStats:
    def test_stats_snapshot_after_runs(self, scheduler, llm):
        n = _node("n0")
        scheduler.on_hit(n)
        scheduler.on_hit(n)
        note = _note("m0")
        scheduler.on_read_depth(note, candidate_text_lookup=lambda c: c)

        stats = scheduler.snapshot_stats()
        assert stats["hits_total"] == 2
        assert stats["question_materializations"] == 1
        assert stats["link_materializations"] == 1
        assert stats["depth_total"] == 1
