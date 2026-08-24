"""Action execution dispatch.

The controller picks an action; this module routes it to the appropriate
handler. Separated from ``loop.py`` so handlers can be swapped or
instrumented independently.

Evidence-flow contract (the generator only ever sees the accumulated
context ``X``, so every iterative action must contribute to it):

* ``READ_BREADTH`` — re-retrieve fresh candidates, excluding only nodes
  already read into ``X`` (not the still-unread current frontier); read
  the entire new frontier into ``X``; advance the frontier. *Read widely.*
* ``READ_DEPTH`` — read the current frontier nodes' own text into ``X``,
  then follow their links and read the neighbours too. *Read deeply.*
"""

from __future__ import annotations

from typing import Callable, Optional

from costrag.core.lifecycle import MaterializationScheduler
from costrag.core.types import Action, ChannelScore
from costrag.index.base import Index
from costrag.instrumentation.stage_tag import stage_tag


def dispatch(
    action: Action,
    *,
    query: str,
    index: Index,
    current_c: list[tuple[str, ChannelScore]],
    read_set: set[str],
    accumulated_x: str,
    scheduler: Optional[MaterializationScheduler],
    merge_obs: Callable[[str, str], str],
    max_read: int = 5,
    k: int = 10,
) -> tuple[list[tuple[str, ChannelScore]], str, set[str]]:
    """Execute an iterative action; return updated ``(C_t, X_t, R_t)``.

    Parameters
    ----------
    action          : The action (must not be FINAL_ANSWER / ABSTAIN —
                      those are terminal and handled in ``loop.py``).
    query           : The original query.
    index           : The retrieval index.
    current_c       : Current frontier candidates ``(id, score)``.
    read_set        : Set of node IDs already read into ``X``.
    accumulated_x   : Accumulated context string ``X``.
    scheduler       : Optional ADM scheduler.
    merge_obs       : Function combining old ``X`` with new observations.
    max_read        : Retained for backward compatibility. The whole new
                      frontier is now read into ``X`` so unread tail nodes
                      are never silently excluded on a subsequent
                      ``READ_BREADTH`` (consistent with ``READ_DEPTH``,
                      which reads its entire frontier).
    k               : Top-k size for re-retrieval; threaded from the
                      controller so ``READ_BREADTH`` uses the controller's
                      ``k`` rather than the index default.

    Returns
    -------
    tuple
        New ``(C_t, X_t, R_t)``.
    """
    if action == Action.READ_BREADTH:
        # Re-retrieve, excluding only nodes already read into X — NOT the
        # current frontier. On round 1 the bootstrap frontier C_0 is still
        # unread; excluding it here (as earlier drafts did) dropped the
        # top-ranked evidence from X entirely — the generator never saw the
        # best candidates. Because every node read this round joins
        # read_set, a later READ_BREADTH still genuinely advances past
        # whatever the previous one consumed.
        with stage_tag("retrieval_breadth"):
            new_c = index.retrieve(
                query=query, k=k, exclude=set(read_set), scheduler=scheduler
            )
        # Read the ENTIRE new frontier into X (consistent with READ_DEPTH),
        # so no retrieved tail node is silently excluded on a later round.
        new_ids = [nid for nid, _ in new_c if nid not in read_set]
        pieces = [index.get_text(nid) for nid in new_ids]
        new_x = merge_obs(accumulated_x, "\n".join(p for p in pieces if p))
        return new_c, new_x, set(read_set) | set(new_ids)

    if action == Action.READ_DEPTH:
        # Read the current frontier nodes themselves, then follow their
        # links and read the neighbours too.
        with stage_tag("retrieval_depth"):
            neighbors_map = index.follow_links(
                [nid for nid, _ in current_c], scheduler=scheduler
            )
        new_ids: list[str] = []
        for nid, _ in current_c:
            if nid not in read_set and nid not in new_ids:
                new_ids.append(nid)
        for _src, neighbor_ids in neighbors_map.items():
            for n_id in neighbor_ids:
                if n_id not in read_set and n_id not in new_ids:
                    new_ids.append(n_id)
        pieces = [index.get_text(n) for n in new_ids]
        new_x = merge_obs(accumulated_x, "\n".join(p for p in pieces if p))
        return current_c, new_x, set(read_set) | set(new_ids)

    raise ValueError(f"dispatch received non-iterative action: {action}")
