"""CostRAG controller main loop with SGT prefilter.

This is the glue: it ties together the gate (SGT), the index (with ADM
scheduling), the planner (LLM fallback), the generator (final answer),
and the trajectory log.

Algorithm
---------
::

    Input: query q, index M, budget L_max
    1. C_0 ← M.retrieve(q, scheduler=ADM)          # cheap + shortlist + scored
    2. θ_high, θ_low ← gate.calibrate(C_0)
    3. history ← fresh
    4. for t = 1..L_max:
        a. decision ← gate.decide(C_t, history, thresholds)
        b. if decision.decisive: a_t ← decision.action  # NO planner call
           else:                  a_t ← planner.choose(state)
        c. a_t ← guards.enforce_invariants(a_t, ...)
        d. if a_t ∈ {FINAL_ANSWER, ABSTAIN}: break
        e. (C_t, X, R) ← dispatch(a_t, ...)
        f. trajectory.log_step(...)
        g. history.update(...)
    5. answer ← generator.generate(q, X)             # final LLM call
    6. return (answer, trajectory)
"""

from __future__ import annotations

from typing import Optional

from costrag.backends.base import LLMClient
from costrag.controller.actions import dispatch
from costrag.controller.guards import enforce_invariants
from costrag.controller.planner import Planner
from costrag.core.gate import GateHistory, ScoreGate
from costrag.core.lifecycle import MaterializationScheduler
from costrag.core.trajectory import Trajectory
from costrag.core.types import Action
from costrag.index.base import Index
from costrag.instrumentation.stage_tag import query_context, stage_tag


def _default_merge(old_x: str, new_obs: str) -> str:
    """Default observation-merging strategy: concatenate with separator."""
    if not new_obs:
        return old_x
    if not old_x:
        return new_obs
    return f"{old_x}\n---\n{new_obs}"


class CostRAGController:
    """The test-time controller.

    Parameters
    ----------
    index             : Retrieval index (TreeIndex or MemoryStore).
    planner_llm       : LLM client for action selection (R5 fallback).
    generator_llm     : LLM client for final answer generation.
    gate              : ScoreGate instance (SGT).
    scheduler         : MaterializationScheduler (ADM).
    l_max             : Max loop iterations. Default 3.
    """

    def __init__(
        self,
        index: Index,
        planner_llm: LLMClient,
        generator_llm: LLMClient,
        gate: ScoreGate,
        scheduler: MaterializationScheduler,
        l_max: int = 3,
        k: int = 10,
        shortlist_n: int = 100,
    ) -> None:
        self.index = index
        self.planner = Planner(planner_llm)
        self.generator = generator_llm
        self.gate = gate
        self.scheduler = scheduler
        self.l_max = l_max
        self.k = k
        self.shortlist_n = shortlist_n

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def answer(
        self, query: str, query_id: str, choices: list[str] | None = None
    ) -> dict:
        """Answer a single query, returning a dict with the answer and trajectory.

        ``choices`` (LoCoMo category-5): forces the 2-choice answer protocol
        for the final generation step.
        """
        with query_context(query_id):
            return self._answer_inner(query, query_id, choices)

    def _answer_inner(
        self, query: str, query_id: str, choices: list[str] | None = None
    ) -> dict:
        traj = Trajectory(query=query, query_id=query_id)

        # 1. Initial retrieval — retrieve a wide pool. Its top-k is the
        #    frontier C_0; the whole shortlist is the calibration pool.
        with stage_tag("retrieval_bootstrap"):
            c_full = self.index.retrieve(
                query, k=self.shortlist_n, scheduler=self.scheduler
            )

        # 2. Threshold calibration — from the size-N shortlist, not the
        #    size-k frontier (review fix R-1; see DESIGN §3.4).
        thresholds = self.gate.calibrate([s for _, s in c_full])
        c_t = c_full[: self.k]

        # 3. State init
        x_t: str = ""
        read_set: set[str] = set()
        history = GateHistory(round=1, last_action=None, has_evidence=False)

        # 4. The loop
        terminated_action: Optional[Action] = None
        for t in range(1, self.l_max + 1):
            history.round = t
            history.has_evidence = bool(x_t)

            decision = self.gate.decide(
                [s for _, s in c_t], history, thresholds
            )
            planner_invoked = False
            if decision.decisive:
                action = decision.action  # type: ignore[assignment]
            else:
                planner_invoked = True
                frontier_summary = "\n".join(
                    f"{nid}: sem={cs.s_sem:.2f} kw={cs.s_kw:.2f}"
                    for nid, cs in c_t[:5]
                )
                action = self.planner.choose(
                    query=query,
                    accumulated_x=x_t,
                    frontier_summary=frontier_summary,
                    round_idx=t,
                    l_max=self.l_max,
                )

            # Apply invariants (e.g., don't FINAL_ANSWER with empty X).
            # rounds_remaining is 0 on the final iteration so the
            # force-termination invariant in guards.py triggers.
            action = enforce_invariants(
                action,
                has_evidence=bool(x_t),
                rounds_remaining=self.l_max - t,
            )

            # Terminal actions
            if action in (Action.FINAL_ANSWER, Action.ABSTAIN):
                terminated_action = action
                traj.log_step(
                    round_idx=t,
                    gate_decision=decision,
                    action_executed=action,
                    planner_invoked=planner_invoked,
                    candidates_in=len(c_t),
                    candidates_new=0,
                    evidence_grew=False,
                )
                break

            # Iterative actions
            before_x = x_t
            old_frontier_ids = {nid for nid, _ in c_t}
            candidates_in = len(c_t)
            new_c, x_t, read_set = dispatch(
                action,
                query=query,
                index=self.index,
                current_c=c_t,
                read_set=read_set,
                accumulated_x=x_t,
                scheduler=self.scheduler,
                merge_obs=_default_merge,
                k=self.k,
            )
            evidence_grew = x_t != before_x
            candidates_new = (
                sum(1 for nid, _ in new_c if nid not in old_frontier_ids)
                if action == Action.READ_BREADTH
                else 0
            )
            c_t = new_c

            traj.log_step(
                round_idx=t,
                gate_decision=decision,
                action_executed=action,
                planner_invoked=planner_invoked,
                candidates_in=candidates_in,
                candidates_new=candidates_new,
                evidence_grew=evidence_grew,
            )

            history.last_action = action
            if decision.reason.startswith("R3"):
                history.consecutive_failures += 1
            else:
                history.consecutive_failures = 0

        # If the loop exited naturally (no terminal action chosen) with no
        # accumulated evidence, abstain rather than generate on empty context.
        if terminated_action is None and not x_t:
            terminated_action = Action.ABSTAIN

        traj.final_action = terminated_action or Action.FINAL_ANSWER
        traj.abstained = terminated_action == Action.ABSTAIN

        # 5. Final generator (skipped if abstained)
        if traj.abstained:
            answer = "[ABSTAIN] insufficient evidence"
        else:
            with stage_tag("generator"):
                answer = self.generator.generate(
                    query=query, context=x_t, choices=choices
                )

        return {
            "answer": answer,
            "trajectory": traj,
            "scheduler_stats": self.scheduler.snapshot_stats(),
        }
