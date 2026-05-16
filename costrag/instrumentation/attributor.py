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

from costrag.core.budget import QueryBudget, StageBudget, aggregate_records, dollars_per_resolved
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

    Returns
    -------
    dict[str, dict]
        Mapping mechanism_tag → {"calls": int, "tokens": int, "dollars": float}.
        A call with multiple tags contributes to each.
    """
    out: dict[str, dict] = defaultdict(lambda: {"calls": 0, "tokens": 0, "dollars": 0.0})
    for r in records:
        tags = r.get("mechanism_tags", [])
        if not tags:
            tags = ["_untagged"]
        from costrag.backends.pricing import cost_of  # local import to avoid cycle
        cost = cost_of(r["model"], r["tokens_in"], r["tokens_out"])
        tokens = r["tokens_in"] + r["tokens_out"]
        for t in tags:
            out[t]["calls"] += 1
            out[t]["tokens"] += tokens
            out[t]["dollars"] += cost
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
            "dollars_per_resolved": float (or inf),
            "by_stage": {stage: {tokens, dollars}},
            "by_mechanism": {tag: {calls, tokens, dollars}},
        }
    """
    records = list(records)  # materialize once
    q_budgets = by_query(records)
    s_budgets = by_stage(records)
    m_breakdown = by_mechanism(records)

    n_q = len(q_budgets)
    total_tokens = sum(b.total_tokens for b in q_budgets.values())
    total_dollars = sum(b.total_dollars for b in q_budgets.values())

    return {
        "n_queries": n_q,
        "total_tokens": total_tokens,
        "total_dollars": total_dollars,
        "tokens_per_query": total_tokens / n_q if n_q else 0.0,
        "dollars_per_query": total_dollars / n_q if n_q else 0.0,
        "dollars_per_resolved": (
            dollars_per_resolved(q_budgets, resolved) if resolved else None
        ),
        "by_stage": {
            s: {"calls": b.calls, "tokens": b.tokens_in + b.tokens_out, "dollars": b.dollars}
            for s, b in s_budgets.items()
        },
        "by_mechanism": m_breakdown,
    }
