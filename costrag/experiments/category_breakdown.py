"""Per-category paired comparison of two methods on a LoCoMo run.

The headline ``ours − best baseline`` gap (``_replay_common.headline_comparison``)
is a single pooled number. When that gap is marginal, the question is *where*
the difference lives — does one method win on the hard categories (Multi-Hop,
Temporal) and lose on the easy ones, or is it flat everywhere?

This script answers that. Given a finished run, it loads two methods' merged,
already-judged result files, pairs rows by ``qa_id``, and reports the
``A − B`` LLM-judge-accuracy gap **per LoCoMo category** with a paired
bootstrap 95% CI. A CI excluding 0 means the per-category gap is significant.

Pure post-processing — no LLM calls, no re-judging. Writes
``runs/category_breakdown.md``.

Usage::

    python -m costrag.experiments.category_breakdown          # ours vs hybrid-rag
    python -m costrag.experiments.category_breakdown --method-a ours --method-b amem
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

from costrag.eval.stats import bootstrap_ci, bootstrap_diff_ci, fmt_ci
from costrag.experiments import _replay_common as common
from costrag.experiments.compare_methods import (
    _BACKBONES,
    _METHODS,
    _latest_stamp,
    _merged_paths,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CATEGORY_NAMES = common._CATEGORY_NAMES


def _load_rows(out_dir: Path, method: str, stamp: str) -> list[dict]:
    """Load a method's merged, judged result file for ``stamp``."""
    path, _ = _merged_paths(out_dir, method, stamp)
    if not path.exists():
        raise SystemExit(f"no merged result file: {path}")
    rows = [
        json.loads(ln)
        for ln in path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    if not rows:
        raise SystemExit(f"empty result file: {path}")
    return rows


def _paired(rows_a: list[dict], rows_b: list[dict]) -> list[tuple[int, float, float]]:
    """Rows shared by both methods with a valid judge verdict on each side.

    Returns a list of ``(category, a_correct, b_correct)`` aligned by qa_id.
    """
    a = {r["qa_id"]: r for r in rows_a}
    b = {r["qa_id"]: r for r in rows_b}
    out: list[tuple[int, float, float]] = []
    for q in sorted(set(a) & set(b)):
        ra, rb = a[q], b[q]
        if isinstance(ra.get("judge_correct"), bool) and isinstance(
            rb.get("judge_correct"), bool
        ):
            out.append(
                (
                    ra["category"],
                    1.0 if ra["judge_correct"] else 0.0,
                    1.0 if rb["judge_correct"] else 0.0,
                )
            )
    return out


def _row(name: str, pairs: list[tuple[int, float, float]]) -> str:
    """Render one markdown table row for a category (or the overall pool)."""
    if not pairs:
        return f"| {name} | 0 | - | - | - | - | - |"
    a = [p[1] for p in pairs]
    b = [p[2] for p in pairs]
    acc_a = statistics.fmean(a)
    acc_b = statistics.fmean(b)
    diff, lo, hi = bootstrap_diff_ci(a, b)
    sig = (lo > 0) or (hi < 0)
    verdict = "significant ✓" if sig else "ns"
    return (
        f"| {name} | {len(pairs)} | {acc_a:.4f} | {acc_b:.4f} | "
        f"{diff:+.4f} | {fmt_ci(lo, hi)} | {verdict} |"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="LoCoMo per-category paired comparison")
    ap.add_argument("--method-a", default="ours", choices=_METHODS)
    ap.add_argument("--method-b", default="hybrid-rag", choices=_METHODS)
    ap.add_argument(
        "--backbone",
        default="deepseek-v4-flash",
        choices=sorted(_BACKBONES),
        help="backbone of the run to analyse",
    )
    ap.add_argument("--stamp", default=None, help="run id (default: latest)")
    ap.add_argument("--out", default="runs/compare")
    ap.add_argument(
        "--report",
        default=None,
        help="report path (default: runs/category_breakdown.md)",
    )
    args = ap.parse_args()

    if args.method_a == args.method_b:
        raise SystemExit("--method-a and --method-b must differ")

    common.load_env()
    out_dir = Path(args.out)
    gen_model = _BACKBONES[args.backbone]["model"]
    stamp = args.stamp or _latest_stamp(out_dir, gen_model)
    if stamp is None:
        raise SystemExit(
            f"no run found for backbone {args.backbone!r} in {out_dir} — "
            f"pass --stamp explicitly"
        )

    rows_a = _load_rows(out_dir, args.method_a, stamp)
    rows_b = _load_rows(out_dir, args.method_b, stamp)
    pairs = _paired(rows_a, rows_b)
    if not pairs:
        raise SystemExit("no commonly-judged questions between the two methods")

    by_cat: dict[int, list[tuple[int, float, float]]] = defaultdict(list)
    for p in pairs:
        by_cat[p[0]].append(p)

    label_a = "CostRAG" if args.method_a == "ours" else args.method_a
    label_b = "CostRAG" if args.method_b == "ours" else args.method_b

    L: list[str] = []
    L.append(f"# Per-category comparison — `{label_a}` vs `{label_b}` — run `{stamp}`")
    L.append("")
    L.append(f"- **Backbone**: `{args.backbone}` (`{gen_model}`)")
    L.append("- **Metric**: LLM-judge accuracy (primary judge, EVAL.md §5)")
    L.append(f"- **Paired questions**: {len(pairs)} (shared `qa_id`, both judged)")
    L.append("")
    L.append(
        "Gap = `acc(A) − acc(B)`, paired bootstrap 95% CI over shared `qa_id`s. "
        "A CI excluding 0 means the per-category gap is significant at 95%."
    )
    L.append("")
    L.append(f"| Category | n | acc {label_a} | acc {label_b} | gap (A−B) | 95% CI | verdict |")
    L.append("|---|--:|--:|--:|--:|---|---|")
    L.append(_row("**Overall**", pairs))
    for cat, name in _CATEGORY_NAMES.items():
        L.append(_row(name, by_cat.get(cat, [])))
    L.append("")

    # Narrative summary: which categories A wins / loses significantly.
    wins, losses = [], []
    for cat, name in _CATEGORY_NAMES.items():
        cp = by_cat.get(cat, [])
        if not cp:
            continue
        a = [p[1] for p in cp]
        b = [p[2] for p in cp]
        diff, lo, hi = bootstrap_diff_ci(a, b)
        if lo > 0:
            wins.append(name)
        elif hi < 0:
            losses.append(name)
    L.append("## Summary")
    L.append("")
    if wins:
        L.append(f"- `{label_a}` **significantly wins**: {', '.join(wins)}.")
    if losses:
        L.append(f"- `{label_a}` **significantly loses**: {', '.join(losses)}.")
    if not wins and not losses:
        L.append(
            f"- No category shows a significant gap — the two methods are "
            f"statistically indistinguishable per category at this sample size."
        )
    L.append("")

    report = "\n".join(L) + "\n"
    report_path = (
        Path(args.report)
        if args.report
        else _REPO_ROOT / "runs" / "category_breakdown.md"
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8")
    print(report)
    print(f"report: {report_path}")


if __name__ == "__main__":
    main()
