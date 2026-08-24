"""Unit tests for cost computation and aggregation."""

from __future__ import annotations

import pytest

from costrag.backends.pricing import cost_of
from costrag.core.budget import (
    QueryBudget,
    aggregate_records,
    cost_of_call,
    dollars_per_resolved,
)


class TestCostOfCall:
    def test_known_model(self):
        # claude-sonnet-4-6: $3 in / $15 out per 1M
        cost = cost_of_call("claude-sonnet-4-6", 1_000_000, 1_000_000)
        assert cost == pytest.approx(3.0 + 15.0)

    def test_free_tier_zero(self):
        cost = cost_of_call("deepseek-r1-free", 1_000_000, 1_000_000)
        assert cost == 0.0

    def test_gpt_5_6_sol_public_pricing(self):
        assert cost_of("gpt-5.6-sol", 1_000_000, 1_000_000) == 35.0

    def test_unknown_model_raises(self):
        with pytest.raises(KeyError):
            cost_of_call("does-not-exist", 100, 100)

    def test_proportional(self):
        c1 = cost_of_call("deepseek-v3-2", 1000, 0)
        c2 = cost_of_call("deepseek-v3-2", 2000, 0)
        assert c2 == pytest.approx(2 * c1)


class TestAggregateRecords:
    def test_groups_by_query_and_stage(self):
        records = [
            {"query_id": "q1", "stage": "planner",
             "model": "claude-sonnet-4-6", "tokens_in": 1000, "tokens_out": 200},
            {"query_id": "q1", "stage": "generator",
             "model": "claude-sonnet-4-6", "tokens_in": 5000, "tokens_out": 500},
            {"query_id": "q2", "stage": "planner",
             "model": "claude-sonnet-4-6", "tokens_in": 800, "tokens_out": 150},
        ]
        out = aggregate_records(records)
        assert set(out.keys()) == {"q1", "q2"}
        assert set(out["q1"].stages.keys()) == {"planner", "generator"}
        assert out["q1"].stages["planner"].tokens_in == 1000
        assert out["q1"].stages["planner"].calls == 1

    def test_total_dollars(self):
        records = [
            {"query_id": "q1", "stage": "planner",
             "model": "claude-sonnet-4-6", "tokens_in": 1_000_000, "tokens_out": 0},
        ]
        out = aggregate_records(records)
        # 1M input at $3/1M = $3
        assert out["q1"].total_dollars == pytest.approx(3.0)


class TestDollarsPerResolved:
    def test_basic(self):
        budgets = {
            "q1": QueryBudget("q1", stages={}),
            "q2": QueryBudget("q2", stages={}),
        }
        # Hack the totals via patching: easier to just feed known stage
        from costrag.core.budget import StageBudget
        s1 = StageBudget("planner", calls=1, tokens_in=0, tokens_out=0, dollars=0.10)
        s2 = StageBudget("planner", calls=1, tokens_in=0, tokens_out=0, dollars=0.20)
        budgets["q1"].stages["planner"] = s1
        budgets["q2"].stages["planner"] = s2

        # Only q1 resolved
        d_per_r = dollars_per_resolved(budgets, {"q1": True, "q2": False})
        # Total cost = 0.10 + 0.20 = 0.30. Resolved = 1. → 0.30
        assert d_per_r == pytest.approx(0.30)

    def test_zero_resolved_is_inf(self):
        d_per_r = dollars_per_resolved({"q1": QueryBudget("q1", {})}, {"q1": False})
        assert d_per_r == float("inf")
