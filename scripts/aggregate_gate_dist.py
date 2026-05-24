"""Aggregate per-query SGT rule firing into the canonical Table 6 layout.

Reads a CostRAG run's ``results-ours-*.jsonl`` produced after the
``compare_methods.py`` patch (which writes ``gate_rule_counts`` /
``n_rounds`` / ``n_planner_calls`` into every record), and prints the
exact numbers needed to fill ``tab:gate-dist``.

Usage:
    python scripts/aggregate_gate_dist.py path/to/results-ours-deepseek-v4-flash.jsonl
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path


def aggregate(path: Path) -> dict:
    rule_totals: Counter[str] = Counter()
    total_rounds = 0
    total_planner = 0
    n_queries = 0
    n_abstain = 0
    missing = 0

    for line in path.open(encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        n_queries += 1
        if rec.get("abstained"):
            n_abstain += 1
        counts = rec.get("gate_rule_counts")
        if counts is None:
            missing += 1
            continue
        for rule, c in counts.items():
            rule_totals[rule] += c
        total_rounds += rec.get("n_rounds", sum(counts.values()))
        total_planner += rec.get("n_planner_calls", 0)

    return {
        "n_queries": n_queries,
        "n_abstain": n_abstain,
        "missing": missing,
        "rule_totals": dict(rule_totals),
        "total_rounds": total_rounds,
        "total_planner": total_planner,
    }


def render_table6(agg: dict) -> str:
    r = agg["rule_totals"]
    total = agg["total_rounds"]
    if total == 0:
        return "(no rounds — empty file?)"
    decisive = r.get("R1", 0) + r.get("R2", 0) + r.get("R3", 0) + r.get("R4", 0)

    def line(name: str, cond: str, val: int) -> str:
        pct = 100.0 * val / total if total else 0.0
        return f"  {name:8s} {cond:24s} rounds={val:>6d}  pct={pct:5.1f}%"

    out = [
        f"n_queries     = {agg['n_queries']}",
        f"n_abstain     = {agg['n_abstain']}",
        f"missing audit = {agg['missing']}",
        f"total_rounds  = {total}",
        f"planner calls = {agg['total_planner']}  (should equal R5)",
        "",
        "Table 6 (tab:gate-dist):",
        line("R1", "Cold start",         r.get("R1", 0)),
        line("R2", "Saturation",         r.get("R2", 0)),
        line("R3", "Failure",            r.get("R3", 0)),
        line("R4", "Forced depth",       r.get("R4", 0)),
        line("R1-R4", "decisive, free",  decisive),
        line("R5", "Ambiguous->planner", r.get("R5", 0)),
    ]
    return "\n".join(out)


def main() -> None:
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(2)
    path = Path(sys.argv[1])
    agg = aggregate(path)
    print(render_table6(agg))


if __name__ == "__main__":
    main()
