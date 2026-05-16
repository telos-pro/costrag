"""Action execution dispatch.

The controller picks an action; this module routes the action to the
appropriate handler. Separated from ``loop.py`` so action handlers can
be swapped or instrumented independently.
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
) -> tuple[list[tuple[str, ChannelScore]], str, set[str]]:
    """Execute an action; return updated (C_t, X_t, R_t).

    Parameters
    ----------
    action          : The action to execute (must not be FINAL_ANSWER /
                      ABSTAIN — those are terminal and handled in loop.py).
    query           : The original query.
    index           : The retrieval index.
    current_c       : Current frontier candidates (id, score).
    read_set        : Set of node IDs already read.
    accumulated_x   : Accumulated context string ``X``.
    scheduler       : Optional ADM scheduler.
    merge_obs       : Function combining old X with new observations into
                      updated X.

    Returns
    -------
    tuple
        New (C_t, X_t, R_t).
    """
    if action == Action.READ_BREADTH:
        with stage_tag("retrieval_breadth"):
            new_c = index.retrieve(
                query=query,
                exclude=read_set,
                scheduler=scheduler,
            )
        return new_c, accumulated_x, read_set

    if action == Action.READ_DEPTH:
        with stage_tag("retrieval_depth"):
            neighbors_map = index.follow_links(
                [nid for nid, _ in current_c],
                scheduler=scheduler,
            )
        # Collect new observations from neighbors
        new_text_pieces: list[str] = []
        new_ids: list[str] = []
        for nid, neighbor_ids in neighbors_map.items():
            for n_id in neighbor_ids:
                if n_id in read_set:
                    continue
                new_text_pieces.append(index.get_text(n_id))
                new_ids.append(n_id)
        new_x = merge_obs(accumulated_x, "\n".join(new_text_pieces))
        new_read = set(read_set) | set(new_ids)
        return current_c, new_x, new_read

    raise ValueError(f"dispatch received non-iterative action: {action}")
