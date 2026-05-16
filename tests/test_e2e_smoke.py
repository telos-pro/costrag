"""End-to-end smoke test.

Asserts that a minimal pipeline using only mock LLM calls:

1. Successfully writes a JSONL token log with the expected stage tags.
2. Records can be re-read and aggregated by the attributor.
3. The summary contains plausible per-stage breakdowns.

This test does not invoke any real model or external API. It exercises
the protocol-level plumbing — every concrete subsystem can be wired in
later without changing this contract.
"""

from __future__ import annotations

from pathlib import Path

from costrag.backends.base import MockLLMClient
from costrag.instrumentation.attributor import load, summary
from costrag.instrumentation.stage_tag import query_context, stage_tag
from costrag.instrumentation.token_log import TokenLog


def test_smoke_log_pipeline(tmp_path: Path):
    """Mock LLM exercises the logging pipeline end-to-end."""
    log_path = tmp_path / "smoke.jsonl"
    log = TokenLog(log_path)
    llm = MockLLMClient(token_log=log)

    # Simulate three queries, each with planner + generator stages.
    for i in range(3):
        with query_context(f"q{i}"):
            with stage_tag("planner"):
                llm.call("choose action: please pick one")
            with stage_tag("generator"):
                llm.call("context: ... question: ... answer:")
    log.close()

    # Verify the log
    records = load(log_path)
    assert len(records) == 6  # 3 queries × 2 stages each

    stages_seen = {r["stage"] for r in records}
    assert stages_seen == {"planner", "generator"}

    # All records should have non-empty query_id
    assert all(r["query_id"].startswith("q") for r in records)

    # All records should have tier=free (mock model)
    assert all(r["tier"] == "free" for r in records)

    # Run the summary aggregator
    s = summary(records)
    assert s["n_queries"] == 3
    assert "planner" in s["by_stage"]
    assert "generator" in s["by_stage"]
    assert s["by_stage"]["planner"]["calls"] == 3
    assert s["by_stage"]["generator"]["calls"] == 3
    # Mock model is free; total $ should be zero
    assert s["total_dollars"] == 0.0


def test_score_gate_decisions_in_isolation():
    """Verify the gate fires deterministically across a simple scenario."""
    from costrag.core.gate import GateHistory, ScoreGate
    from costrag.core.types import Action, ChannelScore

    gate = ScoreGate(alpha=1.0, k_topk=3)

    # C_0 has variance; thresholds will be mean ± 1*std
    c0 = [
        ChannelScore(s_sem=0.1, s_kw=0.1, s_ans=0.1),
        ChannelScore(s_sem=0.5, s_kw=0.5, s_ans=0.5),
        ChannelScore(s_sem=0.9, s_kw=0.9, s_ans=0.9),
    ]
    thresholds = gate.calibrate(c0)

    # R1: cold start
    history = GateHistory(round=1, has_evidence=False)
    decision = gate.decide(c0, history, thresholds)
    assert decision.decisive
    assert decision.action == Action.READ_BREADTH
