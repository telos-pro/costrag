"""Controller trajectory audit log.

A ``Trajectory`` records every action, gate decision, and observation in
a single controller loop run. It is the substrate for:

* Per-round attribution: which rule fired, when the planner was invoked
* SGT efficacy analysis: how often did each rule fire?
* Failure-mode analysis: what trajectories led to abstention?

Trajectories are intentionally small and JSON-serializable, so they can
be persisted alongside the JSONL token log.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from costrag.core.types import Action, GateDecision


@dataclass
class TrajectoryStep:
    """A single iteration of the controller loop."""

    round: int
    gate_decision: GateDecision
    action_executed: Action
    planner_invoked: bool
    candidates_in: int  # |C_t| at start of this round
    candidates_new: int  # newly admitted candidates after the action
    evidence_grew: bool  # did X grow this round?


@dataclass
class Trajectory:
    """End-to-end trajectory of one query.

    Attributes
    ----------
    query       : The original query string.
    query_id    : Identifier matching the JSONL token log.
    steps       : List of per-round trajectory steps.
    final_action: The action that terminated the loop.
    abstained   : Whether the controller chose ABSTAIN.
    """

    query: str
    query_id: str
    steps: list[TrajectoryStep] = field(default_factory=list)
    final_action: Optional[Action] = None
    abstained: bool = False

    def log_step(
        self,
        round_idx: int,
        gate_decision: GateDecision,
        action_executed: Action,
        planner_invoked: bool,
        candidates_in: int,
        candidates_new: int,
        evidence_grew: bool,
    ) -> None:
        self.steps.append(
            TrajectoryStep(
                round=round_idx,
                gate_decision=gate_decision,
                action_executed=action_executed,
                planner_invoked=planner_invoked,
                candidates_in=candidates_in,
                candidates_new=candidates_new,
                evidence_grew=evidence_grew,
            )
        )

    # ------------------------------------------------------------------
    # Attribution helpers (used by analysis CLI)
    # ------------------------------------------------------------------

    @property
    def n_rounds(self) -> int:
        return len(self.steps)

    @property
    def n_planner_calls(self) -> int:
        return sum(1 for s in self.steps if s.planner_invoked)

    @property
    def gate_decision_counts(self) -> dict[str, int]:
        """Histogram over rule names (R1, R2, ..., R5)."""
        out: dict[str, int] = {}
        for s in self.steps:
            # Reasons are like "R2_saturation_agree=0.90" — strip suffix
            key = s.gate_decision.reason.split("_")[0]
            out[key] = out.get(key, 0) + 1
        return out
