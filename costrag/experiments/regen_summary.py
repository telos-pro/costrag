"""Regenerate the cumulative summary tables from a finished run's JSONL.

`runs/summary_table.md` / `runs/summary_compact.md` are pure post-processing
over a run's per-question result files plus its token log — they contain no
information not already on disk. When the table *schema* changes (e.g. new
per-category columns are added) the tables must be rebuilt, but re-running
the experiment, or even re-judging, is unnecessary: every figure is
recomputed from the merged ``results-{method}.jsonl`` (which already carries
``token_f1``, ``category``, ``errored`` and the cached ``judge_correct``)
and the merged ``usage-{method}.jsonl`` token log.

This script does exactly that — **zero LLM calls, no judge** — for one run.

Run layout (see ``compare_methods.py``): each run lives in its own folder
``runs/compare/<stamp>/`` holding ``results-{method}.jsonl`` /
``usage-{method}.jsonl``.

Usage::

    python -m costrag.experiments.regen_summary --stamp 20260517-181511
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from costrag.experiments import _replay_common as common
from costrag.experiments.compare_methods import (
    _BACKBONES,
    _METHODS,
    _merged_paths,
    _run_dir,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _load(path: Path) -> list[dict]:
    return [
        json.loads(ln)
        for ln in path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]


def _backbone_of(model: str) -> str:
    """Map a concrete model id back to its backbone key (or the id itself)."""
    for name, bk in _BACKBONES.items():
        if bk["model"] == model:
            return name
    return model


def _newest_stamp(out_dir: Path) -> str | None:
    """Most recently modified run folder under ``out_dir``."""
    dirs = [d for d in out_dir.iterdir() if d.is_dir()] if out_dir.is_dir() else []
    return max(dirs, key=lambda d: d.stat().st_mtime).name if dirs else None


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Regenerate runs/summary_table.md from a run's JSONL (no LLM calls)"
    )
    ap.add_argument("--stamp", default=None, help="run id (default: newest run folder)")
    ap.add_argument("--out", default="runs/compare", help="dir of per-run folders")
    ap.add_argument(
        "--l-max", type=int, default=3, help="controller budget recorded for 'ours'"
    )
    args = ap.parse_args()

    out_dir = Path(args.out)
    stamp = args.stamp or _newest_stamp(out_dir)
    if stamp is None:
        raise SystemExit(f"no run folders found in {out_dir}")
    run_dir = _run_dir(out_dir, stamp)
    if not run_dir.is_dir():
        raise SystemExit(f"run folder not found: {run_dir}")
    print(f"regenerating summary tables from {run_dir}")

    # Remove the old tables so the rebuild is clean (the schema may have
    # changed since they were last written).
    summary_path = _REPO_ROOT / "runs" / "summary_table.md"
    compact_path = _REPO_ROOT / "runs" / "summary_compact.md"
    for p in (summary_path, compact_path):
        if p.exists():
            p.unlink()

    written = 0
    for method in _METHODS:
        rp, up = _merged_paths(out_dir, method, stamp)
        if not rp.exists():
            print(f"[{method}] no result file — skipped")
            continue
        results = _load(rp)
        if not results:
            print(f"[{method}] empty result file — skipped")
            continue

        # Backbone / model from the token log's first record.
        model, backbone = "-", "-"
        if up.exists():
            recs = _load(up)
            if recs:
                model = recs[0].get("model", "-")
                backbone = _backbone_of(model)

        common.write_summary_table(
            results,
            method=method,
            model=model,
            l_max=args.l_max if method == "ours" else 0,
            stamp=stamp,
            results_path=rp,
            usage_path=up,
            backbone=backbone,
            table_path=summary_path,
        )
        common.write_compact_table(
            results,
            method=method,
            model=model,
            stamp=stamp,
            usage_path=up,
            backbone=backbone,
            table_path=compact_path,
        )
        written += 1
        print(f"[{method}] {len(results)} rows -> summary row appended")

    if not written:
        raise SystemExit(f"no method result files found in {run_dir}")
    print(f"\nregenerated {written} rows for run {stamp}")
    print(f"  {summary_path}")
    print(f"  {compact_path}")


if __name__ == "__main__":
    main()
