"""Recompute LoCoMo comparisons on one shared, valid QA set per backbone."""

from __future__ import annotations

import argparse
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path

from costrag.eval.stats import fmt_ci


METHODS = ("ours", "amem", "memgpt", "memorybank")


def load_rows(path: Path) -> dict[str, dict]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    by_id = {row["qa_id"]: row for row in rows}
    if len(by_id) != len(rows):
        raise ValueError(f"duplicate qa_id in {path}")
    return by_id


def valid(row: dict) -> bool:
    return not row.get("errored") and isinstance(row.get("judge_correct"), bool)


def model_name(run_dir: Path) -> str:
    with (run_dir / "usage-ours.jsonl").open() as handle:
        return json.loads(next(line for line in handle if line.strip()))["model"]


def cluster_bootstrap_diff_ci(
    rows_a: dict[str, dict],
    rows_b: dict[str, dict],
    qa_ids: list[str],
    metric: str,
    *,
    n_resamples: int = 1000,
    seed: int = 0,
) -> tuple[float, float, float]:
    by_cluster: dict[str, list[float]] = defaultdict(list)
    for qa_id in qa_ids:
        row_a, row_b = rows_a[qa_id], rows_b[qa_id]
        cluster = str(row_a["conv_id"])
        if str(row_b["conv_id"]) != cluster:
            raise ValueError(f"conversation mismatch for {qa_id}")
        value_a = float(row_a["judge_correct"] if metric == "jacc" else row_a["token_f1"])
        value_b = float(row_b["judge_correct"] if metric == "jacc" else row_b["token_f1"])
        by_cluster[cluster].append(value_a - value_b)

    all_diffs = [value for values in by_cluster.values() for value in values]
    point = statistics.fmean(all_diffs)
    clusters = sorted(by_cluster)
    if len(clusters) < 2:
        return point, point, point

    rng = random.Random(seed)
    samples = []
    for _ in range(n_resamples):
        chosen = [clusters[rng.randrange(len(clusters))] for _ in clusters]
        diffs = [value for cluster in chosen for value in by_cluster[cluster]]
        samples.append(statistics.fmean(diffs))
    samples.sort()

    def percentile(q: float) -> float:
        pos = q * (len(samples) - 1)
        lo = int(pos)
        hi = min(lo + 1, len(samples) - 1)
        return samples[lo] * (hi - pos) + samples[hi] * (pos - lo)

    return point, percentile(0.025), percentile(0.975)


def analyze(run_dir: Path, ours_results: Path | None = None) -> list[str]:
    rows = {
        method: load_rows(
            ours_results
            if method == "ours" and ours_results
            else run_dir / f"results-{method}.jsonl"
        )
        for method in METHODS
    }
    common = set.intersection(
        *(
            {qa_id for qa_id, row in method_rows.items() if valid(row)}
            for method_rows in rows.values()
        )
    )
    qa_ids = sorted(common)
    if not qa_ids:
        raise ValueError(f"no common valid QA rows in {run_dir}")

    def values(method: str, metric: str) -> list[float]:
        if metric == "jacc":
            return [float(rows[method][qa_id]["judge_correct"]) for qa_id in qa_ids]
        return [float(rows[method][qa_id]["token_f1"]) for qa_id in qa_ids]

    means = {
        method: {metric: statistics.fmean(values(method, metric)) for metric in ("jacc", "f1")}
        for method in METHODS
    }
    lines = [
        f"## {model_name(run_dir)}",
        "",
        f"- Baseline source: `{run_dir}`",
        f"- CostRAG source: `{ours_results or run_dir / 'results-ours.jsonl'}`",
        f"- Common valid QA IDs: **{len(qa_ids)}**",
        f"- Bootstrap clusters: **{len({str(rows['ours'][qa_id]['conv_id']) for qa_id in qa_ids})} conversations**",
        "",
        "| Method | Original rows | Common JAcc | Common F1 |",
        "|---|---:|---:|---:|",
    ]
    for method in METHODS:
        lines.append(
            f"| {method} | {len(rows[method])} | {means[method]['jacc']:.4f} "
            f"| {means[method]['f1']:.4f} |"
        )

    lines += [
        "",
        "| Metric | Strongest baseline | CostRAG − baseline | 95% CI |",
        "|---|---|---:|---|",
    ]
    for metric in ("jacc", "f1"):
        baseline = max(METHODS[1:], key=lambda method: means[method][metric])
        diff, lo, hi = cluster_bootstrap_diff_ci(rows["ours"], rows[baseline], qa_ids, metric)
        lines.append(
            f"| {metric.upper()} | {baseline} ({means[baseline][metric]:.4f}) "
            f"| {diff:+.4f} | {fmt_ci(lo, hi)} |"
        )
    return lines + [""]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dirs", nargs="+", type=Path)
    parser.add_argument(
        "--ours-results",
        action="append",
        type=Path,
        help="CostRAG result file aligned with each run directory; repeat once per run",
    )
    parser.add_argument("--report", type=Path, default=Path("runs/compare/locomo_common_set.md"))
    args = parser.parse_args()
    if args.ours_results and len(args.ours_results) != len(args.run_dirs):
        parser.error("--ours-results must be repeated once per run directory")
    lines = [
        "# LoCoMo common-completed-set audit",
        "",
        "Rows are retained only when all four methods share the QA ID, have no runner error, and have a valid judge verdict.",
        "Confidence intervals use a paired cluster bootstrap over LoCoMo conversations (1,000 resamples, seed 0).",
        "",
    ]
    ours_paths = args.ours_results or [None] * len(args.run_dirs)
    for run_dir, ours_results in zip(args.run_dirs, ours_paths):
        lines.extend(analyze(run_dir, ours_results))
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text("\n".join(lines) + "\n")
    print(args.report.read_text())


if __name__ == "__main__":
    main()
