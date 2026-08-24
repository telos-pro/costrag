"""Post-hoc cost attribution from JSONL logs.

This module turns a raw ``usage.jsonl`` into the tables and breakdowns
the paper reports:

* Per-stage cost decomposition
* Per-mechanism savings attribution (which calls would have happened
  under the baseline but were skipped by SGT / deferred by ADM?)
* Per-query budget summaries
* Aggregate metrics (``$ / resolved query``, ``tokens / query``)

All inputs are JSONL paths; nothing is re-executed. This is the layer
that powers ``costrag analyze`` and ``costrag report``.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Iterable

from costrag.core.budget import (
    QueryBudget,
    StageBudget,
    aggregate_records,
    cost_of_call,
    dollars_per_resolved,
)
from costrag.instrumentation.token_log import TokenLog


def load(path: str | Path) -> list[dict]:
    """Load all records from a JSONL log into memory."""
    return list(TokenLog.read(path))


def by_stage(records: Iterable[dict]) -> dict[str, StageBudget]:
    """Aggregate records into per-stage budgets (across all queries)."""
    out: dict[str, StageBudget] = {}
    for r in records:
        stage = r["stage"]
        if stage not in out:
            out[stage] = StageBudget(stage=stage)
        out[stage].add(model=r["model"], t_in=r["tokens_in"], t_out=r["tokens_out"])
    return out


def by_query(records: Iterable[dict]) -> dict[str, QueryBudget]:
    """Aggregate per-query budgets. Thin wrapper around budget.aggregate_records."""
    return aggregate_records(records)


def by_mechanism(records: Iterable[dict]) -> dict[str, dict]:
    """Group records by mechanism tag.

    A call may carry multiple mechanism tags. To keep the mechanism
    breakdown a true *partition* of the total cost/tokens (so the summed
    mechanism dollars equal ``total_dollars`` rather than exceeding it),
    each call's cost and tokens are split **evenly** across its tags:
    a call with ``k`` tags contributes ``cost / k`` to each tag. Calls
    with no tags are bucketed under ``_untagged``.

    Returns
    -------
    dict[str, dict]
        Mapping mechanism_tag → {"calls": float, "tokens": float, "dollars": float}.
        ``calls`` is fractional for the same reason (a multi-tag call
        counts as ``1/k`` of a call per tag).
    """
    out: dict[str, dict] = defaultdict(lambda: {"calls": 0.0, "tokens": 0.0, "dollars": 0.0})
    for r in records:
        tags = r.get("mechanism_tags", [])
        if not tags:
            tags = ["_untagged"]
        cost = cost_of_call(r["model"], r["tokens_in"], r["tokens_out"])
        tokens = r["tokens_in"] + r["tokens_out"]
        k = len(tags)
        for t in tags:
            out[t]["calls"] += 1.0 / k
            out[t]["tokens"] += tokens / k
            out[t]["dollars"] += cost / k
    return dict(out)


def summary(
    records: Iterable[dict],
    resolved: dict[str, bool] | None = None,
) -> dict:
    """Compute the paper's top-line summary numbers.

    Returns a dict with::

        {
            "n_queries": int,
            "total_tokens": int,
            "total_dollars": float,
            "tokens_per_query": float,
            "dollars_per_query": float,
            "dollars_per_resolved": float or None,
            "by_stage": {stage: {tokens, dollars}},
            "by_mechanism": {tag: {calls, tokens, dollars}},
        }

    ``total_tokens`` / ``total_dollars`` are computed from the *same*
    record iteration that feeds ``by_stage`` (i.e. all records), so that
    per-stage percentages sum to 100%. Computing them from ``by_query``
    instead would silently drop any record missing a ``query_id``.

    ``dollars_per_resolved`` is ``None`` (not ``inf``) when no queries
    resolved, so the result is JSON-serializable with standard ``json``.
    """
    records = list(records)  # materialize once
    q_budgets = by_query(records)
    s_budgets = by_stage(records)
    m_breakdown = by_mechanism(records)

    n_q = len(q_budgets)
    # Totals come from the per-stage budgets — the same iteration over
    # all records — so they always match the by_stage breakdown exactly.
    total_tokens = sum(b.tokens_in + b.tokens_out for b in s_budgets.values())
    total_dollars = sum(b.dollars for b in s_budgets.values())
    # Wall-clock time actually spent inside LLM calls (ms), summed over
    # all records. StageBudget does not carry latency, so sum it here.
    total_latency_ms = sum(float(r.get("latency_ms", 0.0)) for r in records)

    # by_stage must be a true partition of the total.
    stage_tokens = sum(b.tokens_in + b.tokens_out for b in s_budgets.values())
    stage_dollars = sum(b.dollars for b in s_budgets.values())
    assert stage_tokens == total_tokens, (
        f"by_stage tokens {stage_tokens} != total {total_tokens}"
    )
    assert abs(stage_dollars - total_dollars) < 1e-9, (
        f"by_stage dollars {stage_dollars} != total {total_dollars}"
    )

    dpr = None
    if resolved:
        dpr = dollars_per_resolved(q_budgets, resolved)
        if dpr == float("inf"):
            # No queries resolved: report None rather than a non-standard
            # JSON ``Infinity`` literal.
            dpr = None

    return {
        "n_queries": n_q,
        "total_tokens": total_tokens,
        "total_dollars": total_dollars,
        "total_latency_ms": total_latency_ms,
        "tokens_per_query": total_tokens / n_q if n_q else 0.0,
        "dollars_per_query": total_dollars / n_q if n_q else 0.0,
        "dollars_per_resolved": dpr,
        "by_stage": {
            s: {"calls": b.calls, "tokens": b.tokens_in + b.tokens_out, "dollars": b.dollars}
            for s, b in s_budgets.items()
        },
        "by_mechanism": m_breakdown,
    }
