"""Unit tests for State-Gated Traversal (SGT)."""

from __future__ import annotations

from costrag.core.gate import BootstrapReadGate, GateHistory, StateGate
from costrag.core.types import Action, ChannelScore


class TestRules:
    def test_r1_cold_start(self):
        gate = StateGate()
        history = GateHistory(round=1, has_evidence=False)
        decision = gate.decide([], history)
        assert decision.decisive
        assert decision.action == Action.READ_BREADTH
        assert decision.reason.startswith("R1")

    def test_r4_requires_new_candidates(self):
        gate = StateGate()
        history = GateHistory(
            round=2,
            has_evidence=True,
            last_action=Action.READ_BREADTH,
            candidates_new=2,
        )
        decision = gate.decide([], history)
        assert decision.decisive
        assert decision.action == Action.READ_DEPTH
        assert decision.reason.startswith("R4")

    def test_r5_when_breadth_yields_nothing(self):
        gate = StateGate()
        history = GateHistory(
            round=2,
            has_evidence=True,
            last_action=Action.READ_BREADTH,
            candidates_new=0,
        )
        decision = gate.decide([ChannelScore(1.0, 1.0)], history)
        assert not decision.decisive
        assert decision.action is None
        assert decision.reason.startswith("R5")


def test_bootstrap_baseline_only_skips_cold_start():
    gate = BootstrapReadGate()
    cold = gate.decide([], GateHistory(round=1, has_evidence=False))
    after_breadth = gate.decide(
        [],
        GateHistory(
            round=2,
            has_evidence=True,
            last_action=Action.READ_BREADTH,
            candidates_new=2,
        ),
    )
    assert cold.decisive and cold.action == Action.READ_BREADTH
    assert not after_breadth.decisive and after_breadth.action is None
