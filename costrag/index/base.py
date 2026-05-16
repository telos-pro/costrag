"""Common index interface.

Both ``TreeIndex`` (Hybrid RAPTOR) and ``MemoryStore`` (A-MEM-style)
satisfy this interface so the controller can treat them uniformly.
"""

from __future__ import annotations

import abc
from typing import Optional

from costrag.core.lifecycle import MaterializationScheduler
from costrag.core.types import ChannelScore


class Index(abc.ABC):
    """Abstract base for retrievable indices."""

    @abc.abstractmethod
    def retrieve(
        self,
        query: str,
        k: int = 10,
        shortlist_n: int = 100,
        exclude: Optional[set[str]] = None,
        scheduler: Optional[MaterializationScheduler] = None,
    ) -> list[tuple[str, ChannelScore]]:
        """Retrieve top-k candidates with channel scores.

        Implementation must:

        1. Pre-filter to ``shortlist_n`` candidates using cheap channels
           (semantic + keyword).
        2. For each shortlist candidate, compute the answerability score
           (triggering ADM materialization via ``scheduler`` if provided
           and the channel is enabled).
        3. Apply per-query min-max normalization.
        4. Compute min-fusion and return top-k.

        Parameters
        ----------
        query        : Query text.
        k            : Final top-k size.
        shortlist_n  : Cheap-channel shortlist size.
        exclude      : Optional set of node IDs to exclude (e.g. already-read).
        scheduler    : Optional ADM scheduler for on-the-fly materialization.

        Returns
        -------
        list[(str, ChannelScore)]
            Top-k (node_id, ChannelScore) pairs, sorted by min-fusion
            descending.
        """
        ...

    @abc.abstractmethod
    def get_text(self, node_id: str) -> str:
        """Resolve a node ID to its text content."""
        ...

    @abc.abstractmethod
    def follow_links(
        self,
        node_ids: list[str],
        scheduler: Optional[MaterializationScheduler] = None,
    ) -> dict[str, list[str]]:
        """For ``READ_DEPTH``: return neighbors reachable from each node.

        For tree indices: returns children + siblings.
        For memory stores: triggers ADM link materialization on first
        access and returns linked notes.
        """
        ...
