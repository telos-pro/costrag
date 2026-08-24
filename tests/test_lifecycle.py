"""Unit tests for Access-Driven Materialization (ADM).

ADM is memory-side only (DESIGN v0.2): the scheduler defers the A-MEM
link-relation judge to the first ``READ_DEPTH`` access.
"""

from __future__ import annotations

import pytest

from costrag.core.lifecycle import MaterializationScheduler
from costrag.core.types import MemoryNote, NodeState


class _FakeLLM:
    """Tiny LLM stub — judges every candidate as 'elaborates'."""

    def __init__(self):
        self.calls = {"judge": 0}

    def judge_links(self, text: str, cand_texts: list[str]) -> dict[str, str]:
        self.calls["judge"] += 1
        return {str(i): "elaborates" for i in range(len(cand_texts))}


@pytest.fixture
def llm() -> _FakeLLM:
    return _FakeLLM()


@pytest.fixture
def scheduler(llm) -> MaterializationScheduler:
    return MaterializationScheduler(llm=llm)


def _note(note_id: str = "m0") -> MemoryNote:
    return MemoryNote(
        id=note_id,
        text="hello",
        time=0.0,
        embedding=[0.0],
        keywords=["hello"],
        candidates=["m1", "m2"],
    )


class TestNoteLinkMaterialization:
    def test_first_depth_materializes(self, scheduler, llm):
        note = _note()
        materialized = scheduler.on_read_depth(note, candidate_text_lookup=lambda c: c)
        assert materialized
        assert note.links is not None
        assert note.state == NodeState.MATERIALIZED
        assert llm.calls["judge"] == 1

    def test_links_remapped_to_candidate_ids(self, scheduler, llm):
        note = _note()
        scheduler.on_read_depth(note, candidate_text_lookup=lambda c: c)
        # judge_links returns index keys ("0","1"); the scheduler must
        # remap them to candidate note IDs.
        assert set(note.links.keys()) <= {"m1", "m2"}

    def test_subsequent_depth_no_op(self, scheduler, llm):
        note = _note()
        scheduler.on_read_depth(note, candidate_text_lookup=lambda c: c)
        scheduler.on_read_depth(note, candidate_text_lookup=lambda c: c)
        # Only the first call triggers the judge; links are cached.
        assert llm.calls["judge"] == 1

    def test_unrelated_links_dropped(self):
        class _UnrelatedLLM:
            def judge_links(self, text, cand_texts):
                return {str(i): "unrelated" for i in range(len(cand_texts))}

        sched = MaterializationScheduler(llm=_UnrelatedLLM())
        note = _note()
        sched.on_read_depth(note, candidate_text_lookup=lambda c: c)
        # All "unrelated" → materialized, but no links to follow.
        assert note.links == {}
        assert note.state == NodeState.MATERIALIZED

    def test_disable_links(self, llm):
        sched = MaterializationScheduler(llm=llm, enable_links=False)
        note = _note()
        assert not sched.on_read_depth(note, candidate_text_lookup=lambda c: c)
        assert note.links is None

    @pytest.mark.parametrize("k_mat", [2, 3])
    def test_configurable_threshold(self, llm, k_mat):
        sched = MaterializationScheduler(llm=llm, k_mat=k_mat)
        note = _note()
        for _ in range(k_mat - 1):
            assert not sched.on_read_depth(note, candidate_text_lookup=lambda c: c)
            assert note.links is None
        assert sched.on_read_depth(note, candidate_text_lookup=lambda c: c)
        assert llm.calls["judge"] == 1


class TestStats:
    def test_stats_snapshot(self, scheduler, llm):
        note = _note("m0")
        scheduler.on_read_depth(note, candidate_text_lookup=lambda c: c)
        stats = scheduler.snapshot_stats()
        assert stats["link_materializations"] == 1
        assert stats["depth_total"] == 1
