"""History-clustered paired analysis for gate and link ablations."""

from __future__ import annotations

import argparse
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

from costrag.eval.stats import bootstrap_ci, fmt_ci
from costrag.instrumentation import attributor


_COMPARISONS = (
    ("c5", "c4", "SGT \\| ADM off"),
    ("c7", "c6", "SGT \\| ADM on"),
    ("c6", "c4", "ADM \\| SGT off"),
    ("c7", "c5", "ADM \\| SGT on"),
    ("c7", "c4", "Full - neither"),
)

_CONTROL_COMPARISONS = (
    ("c7", "bootstrap", "G2 beyond bootstrap"),
    ("c7", "no-links", "Links (full - never)"),
)


def _history_cluster(conv_id: str) -> str:
    event = re.fullmatch(r"mab_eventqa_(?:65536|131072)_(\d+)", conv_id)
    if event:
        return f"mab_eventqa_book_{event.group(1)}"
    fact = re.fullmatch(r"mab_factconsolidation_(?:mh|sh)_([^_]+)_\d+", conv_id)
    if fact:
        return f"mab_factconsolidation_{fact.group(1)}"
    return conv_id


def history_paired_diff(rows_a: list[dict], rows_b: list[dict], metric: str) -> dict:
    """Average paired QA differences within history, then bootstrap histories."""
    b = {(r["conv_id"], r["qa_id"]): r for r in rows_b if r.get(metric) is not None}
    by_history: dict[str, list[float]] = defaultdict(list)
    for row in rows_a:
        key = (row["conv_id"], row["qa_id"])
        if row.get(metric) is not None and key in b:
            by_history[_history_cluster(row["conv_id"])].append(
                float(row[metric]) - float(b[key][metric])
            )
    history_diffs = [statistics.fmean(values) for values in by_history.values() if values]
    point = statistics.fmean(history_diffs) if history_diffs else 0.0
    lo, hi = bootstrap_ci(history_diffs)
    return {
        "diff": point,
        "lo": lo,
        "hi": hi,
        "histories": len(history_diffs),
        "questions": sum(len(values) for values in by_history.values()),
    }


def _load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _metric_summary(rows: list[dict], metric: str) -> tuple[float, float, int]:
    by_history: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        if row.get(metric) is not None:
            by_history[_history_cluster(row["conv_id"])].append(float(row[metric]))
    values = [value for history in by_history.values() for value in history]
    macro = statistics.fmean(statistics.fmean(v) for v in by_history.values())
    return statistics.fmean(values), macro, len(by_history)


def _cost(run_dirs: list[Path], config: str) -> tuple[float, int]:
    records = [
        record
        for run_dir in run_dirs
        for record in attributor.load(run_dir / f"usage-ours-{config}.jsonl")
    ]
    return float(attributor.summary(records)["total_dollars"]), len(records)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_dirs", nargs="+", type=Path)
    ap.add_argument("--metric", default="judge_correct")
    ap.add_argument("--conv-prefix", default=None)
    ap.add_argument(
        "--controls-run-dir", nargs="+", type=Path,
        help="directory containing bootstrap and no-links result files",
    )
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    configs = ["c4", "c5", "c6", "c7"]
    source_dirs = {config: args.run_dirs for config in configs}
    if args.controls_run_dir:
        for config in ("bootstrap", "no-links"):
            if all(
                (run_dir / f"results-ours-{config}.jsonl").is_file()
                for run_dir in args.controls_run_dir
            ):
                configs.append(config)
                source_dirs[config] = args.controls_run_dir
    rows = {
        config: [
            row
            for run_dir in source_dirs[config]
            for row in _load(run_dir / f"results-ours-{config}.jsonl")
            if args.conv_prefix is None or row["conv_id"].startswith(args.conv_prefix)
        ]
        for config in configs
    }
    keys = {
        config: {(row["conv_id"], row["qa_id"]) for row in config_rows}
        for config, config_rows in rows.items()
    }
    if not all(keys[config] == keys["c4"] for config in keys):
        raise SystemExit("config QA sets are not aligned")
    lines = [
        f"# History-clustered bootstrap ({args.metric})",
        "",
    ]
    if args.conv_prefix is None:
        lines.extend([
            "| Config | Question micro | History macro | History clusters | QA | Cost | Calls |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
    else:
        lines.extend([
            "| Config | Question micro | History macro | History clusters | QA |",
            "|---|---:|---:|---:|---:|",
        ])
    costs: dict[str, float] = {}
    for config, config_rows in rows.items():
        micro, macro, histories = _metric_summary(config_rows, args.metric)
        base = f"| {config.upper()} | {micro:.4f} | {macro:.4f} | {histories} | {len(config_rows)}"
        if args.conv_prefix is None:
            costs[config], calls = _cost(source_dirs[config], config)
            lines.append(f"{base} | ${costs[config]:.4f} | {calls} |")
        else:
            lines.append(base + " |")
    if costs:
        lines.extend([
            "",
            f"C7 costs {(1.0 - costs['c7'] / costs['c4']) * 100:.1f}% less than C4 "
            f"and {(1.0 - costs['c7'] / costs['c5']) * 100:.1f}% less than C5.",
        ])
    lines.extend([
        "",
        "| Comparison | Difference | 95% CI | History clusters | Shared QA |",
        "|---|---:|---:|---:|---:|",
    ])
    comparisons = tuple(
        comparison
        for comparison in _COMPARISONS + _CONTROL_COMPARISONS
        if comparison[0] in rows and comparison[1] in rows
    )
    for a, b, label in comparisons:
        result = history_paired_diff(rows[a], rows[b], args.metric)
        lines.append(
            f"| {label} | {result['diff']:.4f} | {fmt_ci(result['lo'], result['hi'])} "
            f"| {result['histories']} | {result['questions']} |"
        )
    out_dir = args.out or args.run_dirs[0]
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "" if args.conv_prefix is None else "-" + args.conv_prefix.strip("_")
    output = out_dir / f"cluster-bootstrap-{args.metric}{suffix}.md"
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
