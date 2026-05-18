"""Unit tests for the Score-Gated Termination (SGT) rules."""

from __future__ import annotations

import pytest

from costrag.core.gate import GateHistory, ScoreGate
from costrag.core.types import Action, ChannelScore


@pytest.fixture
def gate() -> ScoreGate:
    return ScoreGate(alpha=1.5, k_topk=3, weakest_agreement_threshold=0.8)


def _score(min_value: float) -> ChannelScore:
    """Helper: produce a score whose min-fusion is the given value."""
    return ChannelScore(s_sem=min_value, s_kw=min_value + 0.05)


class TestCalibrate:
    def test_thresholds_from_c0(self, gate: ScoreGate):
        c0 = [_score(v) for v in (0.2, 0.4, 0.5, 0.6, 0.8)]
        theta_high, theta_low = gate.calibrate(c0)
        assert theta_high > theta_low
        # Both should bracket the mean of [0.2, ..., 0.8]
        mean = sum([0.2, 0.4, 0.5, 0.6, 0.8]) / 5
        assert theta_low < mean < theta_high

    def test_empty_c0_returns_permissive(self, gate: ScoreGate):
        theta_high, theta_low = gate.calibrate([])
        assert theta_high == float("inf")
        assert theta_low == float("-inf")


class TestRules:
    def test_r1_cold_start(self, gate: ScoreGate):
        c0 = [_score(0.5) for _ in range(5)]
        thr = gate.calibrate(c0)
        history = GateHistory(round=1, has_evidence=False)
        decision = gate.decide(c0, history, thr)
        assert decision.decisive
        assert decision.action == Action.READ_BREADTH
        assert decision.reason.startswith("R1")

    def test_r2_saturation(self, gate: ScoreGate):
        # Make C_t all above theta_high (use very high scores)
        c0 = [_score(0.4) for _ in range(10)]
        thr = gate.calibrate(c0)
        # Now feed a frontier with all values > theta_high
        c_t = [_score(0.95) for _ in range(3)]
        history = GateHistory(round=2, has_evidence=True)
        decision = gate.decide(c_t, history, thr)
        assert decision.decisive
        assert decision.action == Action.FINAL_ANSWER
        assert decision.reason.startswith("R2")

    def test_r2_blocked_when_no_evidence(self, gate: ScoreGate):
        c0 = [_score(0.4) for _ in range(10)]
        thr = gate.calibrate(c0)
        c_t = [_score(0.95) for _ in range(3)]
        history = GateHistory(round=2, has_evidence=False)
        decision = gate.decide(c_t, history, thr)
        # R2 should NOT fire because no evidence accumulated
        # → falls through to either R3 (no, scores high) / R4 / R5
        assert decision.reason != "R2"
        # Should be R5 (ambiguous) since neither failure nor forced depth
        assert decision.reason.startswith("R5") or decision.reason.startswith("R3")

    def test_r3_failure_retry(self, gate: ScoreGate):
        c0 = [_score(0.5) for _ in range(10)]
        thr = gate.calibrate(c0)
        # All candidates well below theta_low
        c_t = [_score(0.05) for _ in range(3)]
        history = GateHistory(round=2, has_evidence=True, consecutive_failures=0)
        decision = gate.decide(c_t, history, thr)
        assert decision.decisive
        assert decision.action == Action.READ_BREADTH
        assert "R3" in decision.reason

    def test_r3_failure_abstain_after_two(self, gate: ScoreGate):
        c0 = [_score(0.5) for _ in range(10)]
        thr = gate.calibrate(c0)
        c_t = [_score(0.05) for _ in range(3)]
        history = GateHistory(round=3, has_evidence=True, consecutive_failures=1)
        decision = gate.decide(c_t, history, thr)
        assert decision.decisive
        assert decision.action == Action.ABSTAIN

    def test_r2_uses_rrf_frontier_order_not_min_fusion_sort(self, gate: ScoreGate):
        """R2 must evaluate the frontier *as given* (PR-RRF rank order),
        not a min-fusion re-sort. A low-scoring candidate sitting in the
        RRF top-k blocks saturation even if higher-scoring candidates
        exist further down the frontier."""
        c0 = [_score(0.4) for _ in range(10)]
        thr = gate.calibrate(c0)
        # RRF order: a weak candidate at rank 1, strong ones after it.
        # The RRF top-3 = [0.05, 0.95, 0.95] → not all saturated → no R2.
        # (A min-fusion re-sort would float the 0.95s up and wrongly fire.)
        c_t = [_score(0.05)] + [_score(0.95) for _ in range(4)]
        history = GateHistory(round=2, has_evidence=True)
        decision = gate.decide(c_t, history, thr)
        assert not decision.reason.startswith("R2")

    def test_r5_ambiguous_falls_through(self, gate: ScoreGate):
        c0 = [_score(0.4), _score(0.5), _score(0.6),
              _score(0.7), _score(0.45)]
        thr = gate.calibrate(c0)
        # Frontier scores all in the middle of the band
        c_t = [_score(0.5) for _ in range(3)]
        history = GateHistory(
            round=2,
            has_evidence=True,
            last_action=Action.READ_DEPTH,  # not breadth, so R4 won't fire
        )
        decision = gate.decide(c_t, history, thr)
        assert not decision.decisive
        assert decision.action is None
        assert decision.reason.startswith("R5")
