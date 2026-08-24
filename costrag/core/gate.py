"""State-Gated Traversal (SGT).

The gate skips the planner only for two execution-state transitions:
cold start and a breadth read that actually yielded unseen candidates.
All other states fall back to the planner. Retrieval score magnitudes are
deliberately excluded because they are not calibrated answerability signals.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from costrag.core.types import Action, ChannelScore, GateDecision


# ---------------------------------------------------------------------------
# Gate state — history accumulated across rounds
# ---------------------------------------------------------------------------


@dataclass
class GateHistory:
    """Cross-round state needed by the gate's rule evaluation.

    Attributes
    ----------
    round                 : Current loop iteration (1-indexed).
    last_action           : The action executed in the previous round.
    has_evidence          : Whether the accumulated context ``X`` is
                            non-empty (controller invariant).
    candidates_new        : Unseen candidates produced by the previous
                            breadth action.
    """

    round: int = 1
    last_action: Action | None = None
    has_evidence: bool = False
    candidates_new: int = 0
    extras: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# The gate itself
# ---------------------------------------------------------------------------


class StateGate:
    """Resolve only state transitions that do not require semantic judgment."""

    def calibrate(self, c0_scores: Sequence[ChannelScore]) -> None:
        """Compatibility hook for planner-only ablations; no calibration."""
        return None

    # ------------------------------------------------------------------
    # Decide the action (the main entry point)
    # ------------------------------------------------------------------

    def decide(
        self,
        c_t: Sequence[ChannelScore],
        history: GateHistory,
        thresholds: object = None,
    ) -> GateDecision:
        """Apply the state rules in priority order."""

        # R1: cold start — round 1 with no accumulated evidence
        if history.round == 1 and not history.has_evidence:
            return GateDecision(
                decisive=True,
                action=Action.READ_BREADTH,
                reason="R1_cold_start",
            )

        # R4: a successful breadth transition should be followed by depth.
        if (
            history.last_action == Action.READ_BREADTH
            and history.candidates_new > 0
        ):
            return GateDecision(
                decisive=True,
                action=Action.READ_DEPTH,
                reason="R4_breadth_yielded_new_candidates",
            )

        # R5: ambiguous middle — fall back to planner
        return GateDecision(
            decisive=False,
            action=None,
            reason="R5_ambiguous",
        )


class BootstrapReadGate(StateGate):
    """Fair baseline: native cold-start read, planner for later rounds."""

    def decide(
        self,
        c_t: Sequence[ChannelScore],
        history: GateHistory,
        thresholds: object = None,
    ) -> GateDecision:
        if history.round == 1 and not history.has_evidence:
            return GateDecision(
                decisive=True,
                action=Action.READ_BREADTH,
                reason="R1_cold_start",
            )
        return GateDecision(
            decisive=False,
            action=None,
            reason="R5_bootstrap_baseline",
        )


# Backwards-compatible import name used by existing experiment scripts.
ScoreGate = StateGate
