"""Score-Gated Termination (SGT).

The ``ScoreGate`` examines the two-channel min-fusion score
distribution of the current candidate frontier and decides whether the
controller's next action is **obvious without invoking the planner LLM**.

The gate is a pure function over scores. It has no LLM dependency, no
side effects, and is deterministic given its inputs. Calling the gate is
free (microseconds); skipping a planner LLM call saves $0.005–0.02 in
typical balanced-tier configurations.

See DESIGN.md §3 for the full rationale and rule semantics.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Sequence

from costrag.core.score import min_fusion
from costrag.core.types import Action, ChannelScore, GateDecision


# ---------------------------------------------------------------------------
# Weakest-channel agreement (tie-aware; used by R2)
# ---------------------------------------------------------------------------


def _weakest_channel_agreement(top_k: Sequence[ChannelScore]) -> float:
    """Fraction of top-k whose binding (lower) channel is the modal one.

    Tie-aware replacement for ``score.weakest_channel_agreement``, which
    classified every ``s_sem == s_kw`` tie as "sem" — inflating apparent
    agreement. Here exact ties are excluded from the modal count entirely
    (neither channel is genuinely the bottleneck), and the modal channel
    is chosen with a deterministic tie-break ("kw" before "sem") so the
    result is reproducible.

    Returns
    -------
    float in [0, 1]
        Fraction of top-k (over the full top-k denominator) whose binding
        channel coincides with the modal binding channel. ``0.0`` if
        ``top_k`` is empty or every entry is an exact tie.
    """
    if not top_k:
        return 0.0
    binding: list[str] = []
    for cs in top_k:
        if cs.s_sem == cs.s_kw:
            continue  # exact tie: no genuine bottleneck channel
        binding.append("sem" if cs.s_sem < cs.s_kw else "kw")
    if not binding:
        return 0.0
    counts = Counter(binding)
    # Deterministic tie-break: highest count, then channel name order.
    modal_count = max(
        counts.items(), key=lambda kv: (kv[1], kv[0])
    )[1]
    return modal_count / len(top_k)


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
    consecutive_failures  : Count of consecutive R3 (failure) firings.
    has_evidence          : Whether the accumulated context ``X`` is
                            non-empty (controller invariant).
    """

    round: int = 1
    last_action: Action | None = None
    consecutive_failures: int = 0
    has_evidence: bool = False
    extras: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# The gate itself
# ---------------------------------------------------------------------------


class ScoreGate:
    """The SGT gate. See DESIGN.md §3.3 for rule definitions.

    Parameters
    ----------
    alpha : float, default 1.5
        Number of standard deviations above/below the mean of the initial
        candidate pool's min-fusion scores at which θ_high / θ_low are
        set. The single hyperparameter introduced by SGT; subject to
        ablation in Experiment E2.
    k_topk : int, default 10
        Number of top candidates considered for saturation (R2). Should
        match the retrieval system's ``retrieve_k``.
    weakest_agreement_threshold : float, default 0.8
        Minimum fraction of top-k that must agree on the weakest channel
        for R2 to fire.
    """

    def __init__(
        self,
        alpha: float = 1.5,
        k_topk: int = 10,
        weakest_agreement_threshold: float = 0.8,
    ) -> None:
        self.alpha = alpha
        self.k_topk = k_topk
        self.weakest_agreement_threshold = weakest_agreement_threshold

    # ------------------------------------------------------------------
    # Threshold calibration (per-query, from the retrieval shortlist)
    # ------------------------------------------------------------------

    def calibrate(self, c0_scores: Sequence[ChannelScore]) -> tuple[float, float]:
        """Compute (θ_high, θ_low) from the retrieval shortlist.

        The thresholds are mean ± α·std of the min-fusion scores. The
        controller passes the size-N shortlist (not the size-k frontier)
        so the saturation/failure rules are reachable — review fix R-1,
        DESIGN §3.4. Per-query, so the gate adapts to each query's
        difficulty distribution without per-corpus tuning.
        """
        if not c0_scores:
            # Degenerate case: no candidates. Return permissive thresholds
            # so the gate falls through to planner.
            return float("inf"), float("-inf")

        fused = [min_fusion(s) for s in c0_scores]
        n = len(fused)
        if n < 2:
            # Population variance is undefined / zero for n<2; a single
            # sample gives no spread to calibrate against. Return
            # permissive thresholds so the gate falls through to planner.
            return float("inf"), float("-inf")
        mean = sum(fused) / n
        var = sum((f - mean) ** 2 for f in fused) / n
        std = var**0.5
        return mean + self.alpha * std, mean - self.alpha * std

    # ------------------------------------------------------------------
    # Decide the action (the main entry point)
    # ------------------------------------------------------------------

    def decide(
        self,
        c_t: Sequence[ChannelScore],
        history: GateHistory,
        thresholds: tuple[float, float],
    ) -> GateDecision:
        """Apply the five rules in priority order; return a GateDecision.

        Parameters
        ----------
        c_t        : Current frontier candidates' channel scores.
        history    : Cross-round state (see ``GateHistory``).
        thresholds : (θ_high, θ_low) from ``self.calibrate``.

        Returns
        -------
        GateDecision
            ``decisive=True`` if a rule fired; ``decisive=False`` and
            ``action=None`` if the controller must fall back to the
            planner LLM.
        """
        theta_high, theta_low = thresholds
        # ``c_t`` arrives in the retriever's PR-RRF rank order — the exact
        # frontier the controller carries and will answer from. The gate
        # reads each candidate's *magnitude* via ``min_fusion`` but never
        # re-orders the frontier: the ordering is the retriever's, the
        # thresholding is the gate's. (Earlier the gate re-sorted by
        # ``min_fusion``, so its "top-k" diverged from the RRF top-k the
        # controller actually used — gate↔ranker口径错位.)
        fused = [min_fusion(cs) for cs in c_t]

        # R1: cold start — round 1 with no accumulated evidence
        if history.round == 1 and not history.has_evidence:
            return GateDecision(
                decisive=True,
                action=Action.READ_BREADTH,
                reason="R1_cold_start",
            )

        # R2: saturation — the PR-RRF frontier top-k (the candidates the
        #     controller will actually answer from) are *all* above θ_high
        #     AND their weakest channels agree.
        if len(c_t) >= self.k_topk:
            frontier_topk = list(c_t[: self.k_topk])  # RRF order — no re-sort
            if min(min_fusion(cs) for cs in frontier_topk) >= theta_high:
                agreement = _weakest_channel_agreement(frontier_topk)
                if agreement >= self.weakest_agreement_threshold and history.has_evidence:
                    return GateDecision(
                        decisive=True,
                        action=Action.FINAL_ANSWER,
                        reason=f"R2_saturation_agree={agreement:.2f}",
                    )

        # R3: failure — no candidate anywhere in the frontier clears θ_low
        if fused and max(fused) < theta_low:
            if history.consecutive_failures >= 1:
                # second consecutive failure ⇒ abstain
                return GateDecision(
                    decisive=True,
                    action=Action.ABSTAIN,
                    reason="R3_failure_abstain",
                )
            return GateDecision(
                decisive=True,
                action=Action.READ_BREADTH,
                reason="R3_failure_retry",
            )

        # R4: forced depth — previous round was breadth and produced new
        #     high-score candidates
        if history.last_action == Action.READ_BREADTH:
            if any(f >= theta_high for f in fused):
                return GateDecision(
                    decisive=True,
                    action=Action.READ_DEPTH,
                    reason="R4_forced_depth",
                )

        # R5: ambiguous middle — fall back to planner
        return GateDecision(
            decisive=False,
            action=None,
            reason="R5_ambiguous",
        )
