"""Per-call cost computation: tokens × prices.

CostRAG's headline metric is **absolute dollars per resolved query**,
computed by summing per-call ``(tokens_in × p_in + tokens_out × p_out)``
across every stage.

This module is the canonical place where pricing is *applied*. The price
table itself lives in ``costrag.backends.pricing``; this module reads
from it and provides aggregation helpers used by both the scheduler
(real-time budget tracking) and the analysis CLI (post-hoc reports).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from costrag.backends.pricing import cost_of


# ---------------------------------------------------------------------------
# Single-call cost
# ---------------------------------------------------------------------------


def cost_of_call(model: str, tokens_in: int, tokens_out: int) -> float:
    """Return the dollar cost of a single LLM call.

    Parameters
    ----------
    model     : The model identifier (must exist in ``PRICING``).
    tokens_in : Prompt tokens.
    tokens_out: Completion tokens.

    Returns
    -------
    float
        Cost in USD. May be 0.0 for free-tier models.

    Raises
    ------
    KeyError
        If ``model`` is not in the price table. Unknown models must be
        registered explicitly — silent fallback would mask measurement
        errors.

    Notes
    -----
    This is a thin re-export of ``costrag.backends.pricing.cost_of``,
    which holds the single canonical implementation of the cost formula.
    Both public names exist (other modules import each) but share one
    implementation so they can never drift.
    """
    return cost_of(model, tokens_in, tokens_out)


# ---------------------------------------------------------------------------
# Per-stage / per-query aggregation
# ---------------------------------------------------------------------------


@dataclass
class StageBudget:
    """Aggregate cost for a single stage across some set of calls."""

    stage: str
    calls: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    dollars: float = 0.0

    def add(self, model: str, t_in: int, t_out: int) -> None:
        self.calls += 1
        self.tokens_in += t_in
        self.tokens_out += t_out
        self.dollars += cost_of_call(model, t_in, t_out)


@dataclass
class QueryBudget:
    """Aggregate cost for a single query across all stages."""

    query_id: str
    stages: dict[str, StageBudget]

    @property
    def total_dollars(self) -> float:
        return sum(s.dollars for s in self.stages.values())

    @property
    def total_tokens(self) -> int:
        return sum(s.tokens_in + s.tokens_out for s in self.stages.values())


def aggregate_records(records: Iterable[dict]) -> dict[str, QueryBudget]:
    """Aggregate a stream of CallRecord dicts into per-query budgets.

    Parameters
    ----------
    records : iterable of dict
        Each record must contain ``query_id``, ``stage``, ``model``,
        ``tokens_in``, ``tokens_out``.

    Returns
    -------
    dict[str, QueryBudget]
        Mapping from query_id to its budget summary.
    """
    out: dict[str, QueryBudget] = {}
    for r in records:
        qid = r["query_id"]
        stage = r["stage"]
        if qid not in out:
            out[qid] = QueryBudget(query_id=qid, stages={})
        if stage not in out[qid].stages:
            out[qid].stages[stage] = StageBudget(stage=stage)
        out[qid].stages[stage].add(
            model=r["model"],
            t_in=r["tokens_in"],
            t_out=r["tokens_out"],
        )
    return out


# ---------------------------------------------------------------------------
# Headline metric: $ per resolved query
# ---------------------------------------------------------------------------


def dollars_per_resolved(
    budgets: dict[str, QueryBudget],
    resolved: dict[str, bool],
) -> float:
    """Compute the headline ``$ / resolved query`` metric.

    Note this is *not* simply the mean per-query cost. It is::

        Σ cost(q) / |{q : answer(q) is correct}|

    so failed queries still contribute their cost to the numerator while
    not contributing to the denominator. This prevents the metric from
    being gamed by deliberately failing expensive queries.

    Parameters
    ----------
    budgets  : output of ``aggregate_records``
    resolved : dict mapping query_id → bool (was the answer correct?)

    Returns
    -------
    float
        Dollars per resolved query. ``inf`` if zero queries resolved.
    """
    total_cost = sum(b.total_dollars for b in budgets.values())
    n_resolved = sum(1 for qid, ok in resolved.items() if ok)
    if n_resolved == 0:
        return float("inf")
    return total_cost / n_resolved
