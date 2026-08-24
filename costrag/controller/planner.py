"""Planner LLM wrapper.

The planner is the EXPENSIVE component the SGT mechanism gates. This
module wraps the LLM call with the right prompt template and parses
the output into an ``Action``.

A small ``mechanism_tags`` annotation marks calls that *only* happened
because SGT did not fire (i.e., they fell through R5_ambiguous). This
gives the post-hoc analyzer direct attribution of "tokens saved by SGT".
"""

from __future__ import annotations

from costrag.backends.base import LLMClient
from costrag.core.types import Action
from costrag.instrumentation.stage_tag import stage_tag


_PLANNER_PROMPT_TEMPLATE = """You are the controller for an iterative retrieval system.
Given the current query, accumulated evidence, and candidate frontier, decide the next action.

Actions:
- read_breadth: re-run retrieval to find new candidates
- read_depth: follow links from current frontier to gather more evidence
- final_answer: terminate and answer with current evidence
- abstain: terminate with "insufficient evidence"

QUERY: {query}

ACCUMULATED EVIDENCE (X):
{x}

CURRENT FRONTIER (top scores):
{frontier}

Round {round}/{l_max}. Respond with exactly one of: read_breadth, read_depth, final_answer, abstain.
"""


class Planner:
    """Wraps an ``LLMClient`` for the action-selection task."""

    def __init__(self, llm: LLMClient) -> None:
        self.llm = llm

    def choose(
        self,
        *,
        query: str,
        accumulated_x: str,
        frontier_summary: str,
        round_idx: int,
        l_max: int,
    ) -> Action:
        prompt = _PLANNER_PROMPT_TEMPLATE.format(
            query=query,
            x=accumulated_x[:2000],  # bound the prompt
            frontier=frontier_summary[:1000],
            round=round_idx,
            l_max=l_max,
        )
        with stage_tag("planner"):
            # Tag the call so the attributor knows this is an SGT fall-through.
            response = self.llm.call(
                prompt,
                _mechanism_tags=["SGT_fall_through_R5"],
                max_tokens=32,
                temperature=0.0,
            )
        return _parse(response)


def _parse(text: str) -> Action:
    """Parse a free-text planner response into an Action.

    Deterministic and robust to multi-action replies:

    1. If the stripped/lowercased response is *exactly* an action value,
       use it (the prompt asks for exactly one word).
    2. Otherwise pick the action value whose mention occurs LAST in the
       text — the model's final word is its actual decision; iterating
       enum order would bias toward the enum-first action.
    3. If no action value appears at all, fall back to a default.
    """
    text = text.strip().lower()

    # 1. Exact match.
    for a in Action:
        if text == a.value:
            return a

    # 2. Last-mentioned action wins. Deterministic: on a tie at the same
    #    index (impossible for distinct substrings) enum order breaks it.
    best: Action | None = None
    best_pos = -1
    for a in Action:
        pos = text.rfind(a.value)
        if pos > best_pos:
            best_pos = pos
            best = a
    if best is not None:
        return best

    # 3. Defensive default.
    return Action.READ_BREADTH
