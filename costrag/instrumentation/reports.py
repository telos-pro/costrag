"""Render attribution dicts to Markdown / LaTeX / matplotlib.

Used by ``costrag report``. Stub-grade: full implementations write
publication-ready tables and figures.
"""

from __future__ import annotations

from typing import Any


def stage_breakdown_markdown(summary: dict[str, Any]) -> str:
    """Render a per-stage cost breakdown as a Markdown table."""
    lines = ["| Stage | Calls | Tokens | $ | % of total |", "|---|---:|---:|---:|---:|"]
    total = summary["total_dollars"] or 1e-9
    rows = sorted(summary["by_stage"].items(), key=lambda kv: kv[1]["dollars"], reverse=True)
    for stage, data in rows:
        pct = 100.0 * data["dollars"] / total
        lines.append(
            f"| {stage} | {data['calls']} | {data['tokens']:,} | "
            f"${data['dollars']:.4f} | {pct:.1f}% |"
        )
    return "\n".join(lines)


def pareto_figure(runs: list[dict], out_path: str) -> None:
    """Plot the F1 vs $-cost Pareto frontier.

    ``runs`` is a list of dicts each containing::

        {
            "name": str,
            "f1": float,
            "dollars_per_query": float,
            "tokens_per_query": float,
        }

    Implementation stub — uses matplotlib if available.
    """
    raise NotImplementedError(
        "pareto_figure: implement using matplotlib once experiments produce data"
    )
