"""Tests for controller action dispatch — the evidence-flow contract.

Regression guard for the bug where neither action populated the
accumulated context ``X``: the generator only ever sees ``X``, so a
``dispatch`` that returns ``X`` unchanged silently produces empty-context
answers. Both iterative actions must contribute to ``X``.
"""

from __future__ import annotations

from costrag.controller.actions import dispatch
from costrag.controller.loop import _default_merge
from costrag.core.types import Action, ChannelScore
from costrag.index.base import Index


class _FakeIndex(Index):
    """Tiny in-memory index: 4 nodes, a few links."""

    def __init__(self) -> None:
        self._text = {
            "a": "alpha text",
            "b": "beta text",
            "c": "gamma text",
            "d": "delta text",
        }
        self._links = {"a": ["c"], "b": ["d"]}

    def retrieve(self, query, k=10, shortlist_n=100, exclude=None, scheduler=None):
        exclude = exclude or set()
        ids = [i for i in self._text if i not in exclude]
        return [(i, ChannelScore(s_sem=1.0, s_kw=1.0)) for i in ids][:k]

    def get_text(self, node_id):
        return self._text[node_id]

    def follow_links(self, node_ids, scheduler=None):
        return {nid: list(self._links.get(nid, [])) for nid in node_ids}


def test_read_breadth_reads_current_frontier_into_x():
    """Regression: the bootstrap frontier C_0 must be read into X.

    R1 cold-start fires READ_BREADTH while C_0 is still unread. An earlier
    draft excluded the current frontier from re-retrieval, so on round 1
    the top-ranked evidence was never read into X and the generator
    answered from rank-11+ context only. READ_BREADTH must read the
    still-unread frontier.
    """
    idx = _FakeIndex()
    current_c = [("a", ChannelScore(1.0, 1.0))]
    new_c, new_x, new_read = dispatch(
        Action.READ_BREADTH,
        query="q",
        index=idx,
        current_c=current_c,
        read_set=set(),
        accumulated_x="",
        scheduler=None,
        merge_obs=_default_merge,
    )
    # The unread frontier node 'a' must now be read into X — the core fix.
    assert "alpha text" in new_x
    assert "a" in new_read


def test_read_breadth_advances_past_read_nodes():
    """A later READ_BREADTH must not re-retrieve or re-read read nodes."""
    idx = _FakeIndex()
    new_c, new_x, new_read = dispatch(
        Action.READ_BREADTH,
        query="q",
        index=idx,
        current_c=[("b", ChannelScore(1.0, 1.0))],
        read_set={"a"},  # 'a' already read into X
        accumulated_x="alpha text",
        scheduler=None,
        merge_obs=_default_merge,
    )
    # 'a' is already read — excluded from re-retrieval, never appended twice.
    assert "a" not in {nid for nid, _ in new_c}
    assert new_x.count("alpha text") == 1
    # The genuinely-unseen nodes are read in.
    assert "beta text" in new_x


def test_read_depth_reads_frontier_then_neighbours():
    idx = _FakeIndex()
    current_c = [("a", ChannelScore(1.0, 1.0))]
    _, new_x, new_read = dispatch(
        Action.READ_DEPTH,
        query="q",
        index=idx,
        current_c=current_c,
        read_set=set(),
        accumulated_x="",
        scheduler=None,
        merge_obs=_default_merge,
    )
    # The frontier node 'a' itself must be read...
    assert "alpha text" in new_x
    # ...as well as its link neighbour 'c'.
    assert "gamma text" in new_x
    assert {"a", "c"} <= new_read


def test_read_depth_skips_already_read():
    idx = _FakeIndex()
    current_c = [("a", ChannelScore(1.0, 1.0))]
    _, new_x, new_read = dispatch(
        Action.READ_DEPTH,
        query="q",
        index=idx,
        current_c=current_c,
        read_set={"a"},  # 'a' already read
        accumulated_x="prior",
        scheduler=None,
        merge_obs=_default_merge,
    )
    # 'a' is skipped; only the neighbour 'c' is newly read.
    assert "alpha text" not in new_x
    assert "gamma text" in new_x
