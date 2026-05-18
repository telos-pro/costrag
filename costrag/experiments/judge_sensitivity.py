"""Judge sensitivity analysis for the LoCoMo method comparison.

The pre-registered primary metric is **LLM-judge accuracy** with a single
fixed judge (``gpt-5``; ``EVAL.md`` §5). A single-judge headline metric
invites the obvious reviewer question: *does the ranking survive a different
judge?* This script answers it. It re-judges an already-answered run
(produced by ``compare_methods.py``) with a **second** judge model and
reports three things:

1. **Inter-judge agreement** — raw agreement and Cohen's κ between the
   primary and the secondary judge, overall and per LoCoMo category. A high
   κ means the primary judge is not idiosyncratic.
2. **Per-method judge accuracy under each judge** — the full method ranking
   recomputed with the secondary judge.
3. **Headline robustness** — the ``ours − best baseline`` gap under *each*
   judge, with a paired bootstrap 95% CI. If the gap stays positive and
   significant under both judges, the headline claim is judge-robust.

The script never re-runs the answering pipeline and never mutates the run's
result files: the secondary verdicts live only in the on-disk judge cache
(so re-runs are free) and in the emitted report ``runs/judge_sensitivity.md``.

Usage::

    python -m costrag.experiments.judge_sensitivity \\
        --backbone deepseek-v4-flash --secondary-judge gpt-4o

A cheap check on a per-method random subsample::

    python -m costrag.experiments.judge_sensitivity --sample 200
"""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from costrag.backends.openai_client import OpenAIClient
from costrag.eval.judge import JUDGE_MODEL, LLMJudge, assert_distinct
from costrag.eval.stats import (
    bootstrap_diff_ci,
    cohens_kappa,
    fmt_ci,
    kappa_label,
)
from costrag.experiments import _replay_common as common
from costrag.experiments.compare_methods import (
    _BACKBONES,
    _METHODS,
    _latest_stamp,
    _merged_paths,
    _run_dir,
)
from costrag.instrumentation.token_log import TokenLog

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CATEGORY_NAMES = common._CATEGORY_NAMES


def _judge_client(judge_model: str, token_log: TokenLog) -> OpenAIClient:
    """Build an ``OpenAIClient`` for a judge model.

    If ``judge_model`` is a known backbone key it reuses that backbone's
    endpoint config (so a DeepSeek judge works); otherwise it is assumed to
    be an OpenAI model reachable with ``OPENAI_API_KEY``.
    """
    if judge_model in _BACKBONES:
        bk = _BACKBONES[judge_model]
        return OpenAIClient(
            model=bk["model"],
            token_log=token_log,
            api_model=bk["api_model"],
            base_url=bk["base_url"],
            api_key=os.getenv(bk["key_env"]),
            extra_body=bk.get("extra_body"),
            default_temperature=0.0,
        )
    return OpenAIClient(
        model=judge_model,
        token_log=token_log,
        api_key=os.getenv("OPENAI_API_KEY"),
        default_temperature=0.0,
    )


def _load_method_rows(out_dir: Path, method: str, stamp: str) -> list[dict] | None:
    """Load a method's merged, already-judged result file for ``stamp``."""
    path, _ = _merged_paths(out_dir, method, stamp)
    if not path.exists():
        return None
    rows = [
        json.loads(ln)
        for ln in path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    return rows or None


def _judge_secondary(rows: list[dict], judge: LLMJudge, workers: int) -> None:
    """Score every row with the secondary judge, in place.

    Adds ``judge_correct_secondary`` (bool, or ``None`` if the judge call
    itself failed). Errored / empty predictions are scored incorrect without
    an LLM call, exactly as the primary judge does.
    """
    def _one(r: dict) -> None:
        try:
            verdict = judge.judge(
                r["question"],
                r.get("gold", ""),
                r.get("prediction", ""),
                errored=bool(r.get("errored")),
            )
            r["judge_correct_secondary"] = bool(verdict["correct"])
        except Exception as exc:  # noqa: BLE001 - analysis must survive failures
            r["judge_correct_secondary"] = None
            r["judge_secondary_reason"] = f"judge call failed: {exc!r}"

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        list(pool.map(_one, rows))


def _acc(rows: list[dict], key: str) -> tuple[float | None, int]:
    """Mean accuracy over rows whose verdict under ``key`` is a valid bool."""
    vals = [1.0 if r[key] else 0.0 for r in rows if isinstance(r.get(key), bool)]
    return (statistics.fmean(vals) if vals else None), len(vals)


def _best_baseline(
    results_by_method: dict[str, list[dict]], key: str, ours_key: str = "ours"
) -> tuple[str | None, float]:
    """Highest-accuracy baseline (≠ ours) under verdict field ``key``."""
    best_name, best_acc = None, -1.0
    for name, rows in results_by_method.items():
        if name == ours_key:
            continue
        acc, _ = _acc(rows, key)
        if acc is not None and acc > best_acc:
            best_name, best_acc = name, acc
    return best_name, best_acc


def _paired_gap(
    ours: list[dict], baseline: list[dict], key: str
) -> tuple[int, float, float, float] | None:
    """Paired ``ours − baseline`` gap under verdict ``key``, bootstrap CI.

    Pairs rows by ``qa_id``, keeping only questions where both methods have
    a valid verdict. Returns ``(n, diff, lo, hi)`` or ``None`` if no pairs.
    """
    o = {r["qa_id"]: r for r in ours}
    b = {r["qa_id"]: r for r in baseline}
    shared = sorted(
        q
        for q in (set(o) & set(b))
        if isinstance(o[q].get(key), bool) and isinstance(b[q].get(key), bool)
    )
    if not shared:
        return None
    a = [1.0 if o[q][key] else 0.0 for q in shared]
    c = [1.0 if b[q][key] else 0.0 for q in shared]
    diff, lo, hi = bootstrap_diff_ci(a, c)
    return len(shared), diff, lo, hi


def _agreement(rows: list[dict]) -> tuple[int, float | None, float | None]:
    """``(n, raw_agreement, cohens_kappa)`` over rows with both verdicts."""
    pairs = [
        (bool(r["judge_correct"]), bool(r["judge_correct_secondary"]))
        for r in rows
        if isinstance(r.get("judge_correct"), bool)
        and isinstance(r.get("judge_correct_secondary"), bool)
    ]
    if not pairs:
        return 0, None, None
    a = [p[0] for p in pairs]
    b = [p[1] for p in pairs]
    raw = sum(1 for x, y in zip(a, b) if x == y) / len(pairs)
    return len(pairs), raw, cohens_kappa(a, b)


def _build_report(
    *,
    stamp: str,
    backbone: str,
    gen_model: str,
    secondary_judge: str,
    sample: int | None,
    results_by_method: dict[str, list[dict]],
    judge_calls: int,
) -> str:
    """Render the markdown sensitivity report."""
    all_rows = [r for rows in results_by_method.values() for r in rows]
    L: list[str] = []
    L.append(f"# Judge Sensitivity Analysis — run `{stamp}`")
    L.append("")
    L.append(f"- **Primary judge**: `{JUDGE_MODEL}` (pre-registered, EVAL.md §5)")
    L.append(f"- **Secondary judge**: `{secondary_judge}`")
    L.append(f"- **Backbone (generator under test)**: `{backbone}` (`{gen_model}`)")
    scope = f"per-method random subsample of {sample}" if sample else "full run"
    L.append(f"- **Scope**: {scope}")
    L.append(f"- **Secondary judge LLM calls (cache misses)**: {judge_calls}")
    L.append("")
    L.append(
        "The secondary verdicts are not written back into the run's result "
        "files; they live only in the judge cache and in this report."
    )
    L.append("")

    # --- 1. inter-judge agreement -----------------------------------------
    L.append("## 1. Inter-judge agreement")
    L.append("")
    L.append("| Scope | n | Raw agreement | Cohen's κ | κ label |")
    L.append("|---|--:|--:|--:|---|")
    n, raw, kappa = _agreement(all_rows)
    if n:
        L.append(
            f"| **Overall** | {n} | {raw:.4f} | {kappa:.4f} | {kappa_label(kappa)} |"
        )
    by_cat: dict[int, list[dict]] = defaultdict(list)
    for r in all_rows:
        by_cat[r["category"]].append(r)
    for cat, name in _CATEGORY_NAMES.items():
        cn, craw, ckappa = _agreement(by_cat.get(cat, []))
        if cn:
            L.append(
                f"| {name} | {cn} | {craw:.4f} | {ckappa:.4f} | {kappa_label(ckappa)} |"
            )
    L.append("")
    L.append(
        "*κ labels (Landis & Koch 1977): ≤0.20 slight · ≤0.40 fair · "
        "≤0.60 moderate · ≤0.80 substantial · >0.80 almost perfect.*"
    )
    L.append("")

    # --- 2. per-method accuracy under each judge --------------------------
    L.append("## 2. Per-method judge accuracy under each judge")
    L.append("")
    L.append(
        f"| Method | Acc (`{JUDGE_MODEL}`) | Acc (`{secondary_judge}`) | Δ (sec − pri) |"
    )
    L.append("|---|--:|--:|--:|")
    for method in _METHODS:
        rows = results_by_method.get(method)
        if not rows:
            continue
        pri, _ = _acc(rows, "judge_correct")
        sec, _ = _acc(rows, "judge_correct_secondary")
        label = "**CostRAG**" if method == "ours" else method
        if pri is None or sec is None:
            L.append(f"| {label} | - | - | - |")
        else:
            L.append(f"| {label} | {pri:.4f} | {sec:.4f} | {sec - pri:+.4f} |")
    L.append("")

    # --- 3. headline robustness -------------------------------------------
    L.append("## 3. Headline robustness — `ours − best baseline`")
    L.append("")
    L.append("| Judge | ours | best baseline | gap | paired 95% CI | n | verdict |")
    L.append("|---|--:|---|--:|---|--:|---|")
    ours_rows = results_by_method.get("ours")
    holds: list[bool] = []
    for judge_name, key in (
        (JUDGE_MODEL, "judge_correct"),
        (secondary_judge, "judge_correct_secondary"),
    ):
        if not ours_rows:
            continue
        ours_acc, _ = _acc(ours_rows, key)
        bname, bacc = _best_baseline(results_by_method, key)
        if ours_acc is None or bname is None:
            continue
        gap = _paired_gap(ours_rows, results_by_method[bname], key)
        if gap is None:
            continue
        n_pair, diff, lo, hi = gap
        sig = (lo > 0) or (hi < 0)
        positive_sig = sig and diff > 0
        holds.append(positive_sig)
        verdict = (
            "significant ✓" if positive_sig
            else ("significant (negative)" if sig else "not significant")
        )
        L.append(
            f"| `{judge_name}` | {ours_acc:.4f} | {bname} ({bacc:.4f}) | "
            f"{diff:+.4f} | {fmt_ci(lo, hi)} | {n_pair} | {verdict} |"
        )
    L.append("")
    if holds and all(holds):
        L.append(
            "**Conclusion:** the headline result — CostRAG beats the best "
            "baseline in LLM-judge accuracy — holds with a significant "
            "positive gap under **both** judges. The claim is judge-robust."
        )
    elif holds and any(holds):
        L.append(
            "**Conclusion:** the headline gap is significant under one judge "
            "but not the other — the claim is **judge-sensitive** and should "
            "be reported with this caveat."
        )
    else:
        L.append(
            "**Conclusion:** the headline gap is not significantly positive "
            "under both judges — re-examine before claiming a win."
        )
    L.append("")
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="LoCoMo judge sensitivity analysis")
    ap.add_argument(
        "--backbone",
        default="deepseek-v4-flash",
        choices=sorted(_BACKBONES),
        help="backbone of the answered run being re-judged",
    )
    ap.add_argument(
        "--secondary-judge",
        default="gpt-4o",
        help="second judge model (a backbone key, or any OpenAI model id)",
    )
    ap.add_argument(
        "--stamp",
        default=None,
        help="run id to analyse (default: latest run for the backbone)",
    )
    ap.add_argument(
        "--methods",
        default=",".join(_METHODS),
        help=f"comma-separated subset of: {','.join(_METHODS)}",
    )
    ap.add_argument(
        "--sample",
        type=int,
        default=None,
        help="judge only a random subsample of this many questions "
        "(seeded; shared across methods) — cheaper sensitivity check",
    )
    ap.add_argument("--judge-workers", type=int, default=6)
    ap.add_argument("--out", default="runs/compare")
    ap.add_argument(
        "--report",
        default=None,
        help="report path (default: runs/judge_sensitivity.md)",
    )
    args = ap.parse_args()

    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    for m in methods:
        if m not in _METHODS:
            raise SystemExit(f"unknown method {m!r}; choose from {_METHODS}")

    common.load_env()
    bk = _BACKBONES[args.backbone]
    gen_model = bk["model"]

    # The secondary judge must differ from BOTH the system generator
    # (anti-self-preference) and the primary judge (or it is not a second
    # opinion at all).
    sec_model = (
        _BACKBONES[args.secondary_judge]["model"]
        if args.secondary_judge in _BACKBONES
        else args.secondary_judge
    )
    assert_distinct(sec_model, gen_model)
    if sec_model == JUDGE_MODEL:
        raise SystemExit(
            f"--secondary-judge {sec_model!r} equals the primary judge "
            f"{JUDGE_MODEL!r} — pick a different model."
        )

    out_dir = Path(args.out)
    stamp = args.stamp or _latest_stamp(out_dir, gen_model)
    if stamp is None:
        raise SystemExit(
            f"no run found for backbone {args.backbone!r} in {out_dir} — "
            f"pass --stamp explicitly"
        )
    print(f"analysing run {stamp} (backbone {args.backbone}, generator {gen_model})")

    # Load each method's merged, already-judged result file.
    results_by_method: dict[str, list[dict]] = {}
    for method in methods:
        rows = _load_method_rows(out_dir, method, stamp)
        if rows is None:
            print(f"[{method}] no merged result file for stamp {stamp} — skipped")
            continue
        results_by_method[method] = rows
    if not results_by_method:
        raise SystemExit(f"no result files for stamp {stamp!r} in {out_dir}")
    if "ours" not in results_by_method:
        print("WARNING: 'ours' not in the run — headline robustness skipped")

    # Optional shared subsample: pick qa_ids once so every method is judged
    # on the same questions (keeps the paired headline comparison valid).
    if args.sample is not None:
        all_qa = sorted({r["qa_id"] for rows in results_by_method.values() for r in rows})
        keep = set(random.Random(0).sample(all_qa, min(args.sample, len(all_qa))))
        for method in results_by_method:
            results_by_method[method] = [
                r for r in results_by_method[method] if r["qa_id"] in keep
            ]
        print(f"subsample: {len(keep)} shared questions per method")

    # Build the secondary judge (own TokenLog so judge $ is an eval expense).
    judge_log = TokenLog(_run_dir(out_dir, stamp) / "usage-judge2.jsonl")
    judge_llm = _judge_client(args.secondary_judge, judge_log)
    judge = LLMJudge(judge_llm, out_dir / "judge_cache.jsonl")

    total_rows = sum(len(v) for v in results_by_method.values())
    print(
        f"re-judging {total_rows} rows across {len(results_by_method)} methods "
        f"with secondary judge {sec_model!r} ..."
    )
    for method, rows in results_by_method.items():
        _judge_secondary(rows, judge, workers=args.judge_workers)
        pri, _ = _acc(rows, "judge_correct")
        sec, _ = _acc(rows, "judge_correct_secondary")
        ps = f"{pri:.4f}" if pri is not None else "-"
        ss = f"{sec:.4f}" if sec is not None else "-"
        print(f"  [{method}] acc primary={ps}  secondary={ss}")
    judge_log.close()

    report = _build_report(
        stamp=stamp,
        backbone=args.backbone,
        gen_model=gen_model,
        secondary_judge=sec_model,
        sample=args.sample,
        results_by_method=results_by_method,
        judge_calls=judge.calls,
    )
    report_path = (
        Path(args.report) if args.report else _REPO_ROOT / "runs" / "judge_sensitivity.md"
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8")
    print(f"\nsecondary judge LLM calls (cache misses): {judge.calls}")
    print(f"report: {report_path}")
    print("\n" + report)


if __name__ == "__main__":
    main()
