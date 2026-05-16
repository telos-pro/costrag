"""Deterministic safety guards.

Some controller invariants are not really "gate rules" — they're
absolute requirements (e.g., "never return FINAL_ANSWER with empty
evidence"). Those are enforced here, after the SGT or planner has
already chosen an action.

This module is the place to add post-hoc rule corrections without
polluting either the gate or the planner.
"""

from __future__ import annotations

from costrag.core.types import Action


def enforce_invariants(
    chosen: Action,
    has_evidence: bool,
    rounds_remaining: int,
) -> Action:
    """Override clearly-invalid action choices.

    Current invariants:

    * If FINAL_ANSWER is chosen but ``X`` is empty → force READ_BREADTH.
    * If no rounds remain → force FINAL_ANSWER (or ABSTAIN if no evidence).
    """
    if chosen == Action.FINAL_ANSWER and not has_evidence:
        return Action.READ_BREADTH
    if rounds_remaining <= 0:
        return Action.FINAL_ANSWER if has_evidence else Action.ABSTAIN
    return chosen
