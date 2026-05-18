"""Shared plumbing for the LoCoMo replay / comparison experiments.

The metric scoring, per-run console report, cost lookup, ``.env`` load,
and the cumulative ``runs/summary_table.md`` writer are method-agnostic:
``replay_locomo.py`` (ours) and ``compare_methods.py`` (baseline / A-mem /
ours) both import them from here so there is a single source of truth for
the summary-table schema and the metric set.
"""

from __future__ import annotations

import os
import statistics
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from costrag.data.eval import bert_f1, exact_match, rouge_2, rouge_l, sbert_sim, token_f1
from costrag.eval.stats import bootstrap_ci, bootstrap_diff_ci, fmt_ci
from costrag.instrumentation import attributor

# LoCoMo QA category id -> human-readable name (see locomo_loader docstring).
_CATEGORY_NAMES: dict[int, str] = {
    1: "Multi-Hop",
    2: "Temporal",
    3: "Open-Domain",
    4: "Single-Hop",
    5: "Adversarial",
}

# Repo root: <root>/costrag/experiments/_replay_common.py -> parents[2].
_REPO_ROOT = Path(__file__).resolve().parents[2]


def load_env() -> None:
    """Load ``<repo>/.env`` into the environment if present (OPENAI_API_KEY)."""
    env_path = _REPO_ROOT / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, _, val = line.partition("=")
            os.environ.setdefault(key.strip(), val.strip())


def mean(values: list) -> float | None:
    """Mean of a metric column, ignoring ``None`` (missing) entries.

    Returns ``None`` when every entry is missing (e.g. bert_f1 when the
    optional ``bert-score`` package is not installed).
    """
    nums = [v for v in values if v is not None]
    return sum(nums) / len(nums) if nums else None


def fmt(value: float | None) -> str:
    """Render a metric mean for a table cell ('-' when unavailable)."""
    return f"{value:.4f}" if value is not None else "-"


# Display name for the "ours" pipeline in result tables. The internal
# method key stays "ours" everywhere (runner dispatch, headline_comparison);
# only the rendered table cell uses the paper-facing name, bolded.
_OURS_DISPLAY = "CostRAG"


def _method_cell(method: str) -> str:
    """Render the Method-column cell: the 'ours' pipeline shows as a bold
    ``**CostRAG**`` (paper name); every baseline shows its plain key."""
    return f"**{_OURS_DISPLAY}**" if method == "ours" else method


def _write_table(table_path: Path, columns: list[str], row: list[str]) -> Path:
    """Append ``row`` to a markdown table at ``table_path``.

    Appends if the file already opens with a header matching ``columns``;
    otherwise (new file, or a stale schema) the table is rebuilt. Shared
    by the full summary table and the compact table.
    """
    table_path.parent.mkdir(parents=True, exist_ok=True)
    header = "| " + " | ".join(columns) + " |"
    sep = "| " + " | ".join("---" for _ in columns) + " |"
    line = "| " + " | ".join(row) + " |"

    existing = ""
    append_to_existing = False
    if table_path.exists():
        existing = table_path.read_text(encoding="utf-8").rstrip("\n")
        if existing.splitlines()[:1] == [header]:
            append_to_existing = True

    if append_to_existing:
        new_text = existing + "\n" + line + "\n"
    else:
        new_text = "\n".join([header, sep, line]) + "\n"
    table_path.write_text(new_text, encoding="utf-8")
    return table_path


def score_prediction(prediction: str, qa, embedder) -> dict:
    """Compute the six per-question metrics for one prediction.

    Returns just the metric fields; the caller merges in identity fields
    (qa_id, conv_id, category, ...). Method-agnostic.
    """
    return {
        "token_f1": token_f1(prediction, qa.references),
        "exact_match": exact_match(prediction, qa.references),
        "rouge_l": rouge_l(prediction, qa.references),
        "rouge_2": rouge_2(prediction, qa.references),
        "bert_f1": bert_f1(prediction, qa.references),
        "sbert_sim": sbert_sim(prediction, qa.references, embedder),
    }


def judge_results(results: list[dict], judge, workers: int = 6) -> int:
    """Score each result row with the LLM judge, in place.

    Adds ``judge_correct`` (bool, or ``None`` if the judge call itself
    failed) and ``judge_reason`` (str) to every row. Verdicts are cached on
    disk by the judge, so a re-run only re-judges rows still missing a
    verdict. Errored / empty predictions are scored incorrect without an
    LLM call.

    A judge call that exhausts its retries must NOT sink the whole run
    (answering is already done and on disk) — such rows get
    ``judge_correct=None`` and are excluded from accuracy. Returns the
    number of rows left un-judged.
    """
    def _one(r: dict) -> None:
        try:
            verdict = judge.judge(
                r["question"],
                r.get("gold", ""),
                r.get("prediction", ""),
                errored=bool(r.get("errored")),
            )
            r["judge_correct"] = bool(verdict["correct"])
            r["judge_reason"] = verdict.get("reason", "")
        except Exception as exc:  # noqa: BLE001 - run must survive judge failures
            r["judge_correct"] = None
            r["judge_reason"] = f"judge call failed: {exc!r}"

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        list(pool.map(_one, results))
    failed = sum(1 for r in results if r.get("judge_correct") is None)
    if failed:
        print(
            f"  WARNING: {failed} rows un-judged (judge calls failed) — "
            f"excluded from accuracy; re-run with --resume to fill them in."
        )
    return failed


def _judge_acc(rows: list[dict]) -> float | None:
    """Mean LLM-judge accuracy over rows with a valid (non-None) verdict."""
    vals = [
        1.0 if r["judge_correct"] else 0.0
        for r in rows
        if isinstance(r.get("judge_correct"), bool)
    ]
    return statistics.fmean(vals) if vals else None


def _judge_stats(rows: list[dict]) -> tuple[float | None, tuple | None, int]:
    """Return ``(judge_acc, 95%CI, n_judged)`` over rows with a valid verdict.

    ``judge_correct=None`` (the judge call itself failed) is excluded, so a
    handful of failed judge calls do not silently depress accuracy.
    """
    vals = [
        1.0 if r["judge_correct"] else 0.0
        for r in rows
        if isinstance(r.get("judge_correct"), bool)
    ]
    if not vals:
        return None, None, 0
    acc = statistics.fmean(vals)
    ci = bootstrap_ci(vals) if len(vals) > 1 else (acc, acc)
    return acc, ci, len(vals)


def headline_comparison(
    results_by_method: dict[str, list[dict]],
    *,
    ours_key: str = "ours",
) -> None:
    """Print the headline (ours - best baseline) judge-accuracy gap with CI.

    The difference is paired by ``qa_id`` so the bootstrap CI is valid; a CI
    excluding 0 means the gap is significant at 95%.
    """
    if ours_key not in results_by_method:
        return
    ours = {r["qa_id"]: r for r in results_by_method[ours_key]}
    if not ours or not any(
        isinstance(r.get("judge_correct"), bool) for r in ours.values()
    ):
        return

    print("\n=== headline: ours vs. best baseline (LLM-judge accuracy) ===")
    best_name, best_acc = None, -1.0
    for name, rows in results_by_method.items():
        if name == ours_key:
            continue
        acc = _judge_acc(rows)
        if acc is not None and acc > best_acc:
            best_name, best_acc = name, acc
    if best_name is None:
        return

    base = {r["qa_id"]: r for r in results_by_method[best_name]}
    # Pair by qa_id; keep only pairs where BOTH rows have a valid verdict.
    shared = sorted(
        q
        for q in (set(ours) & set(base))
        if isinstance(ours[q].get("judge_correct"), bool)
        and isinstance(base[q].get("judge_correct"), bool)
    )
    if not shared:
        print("  (no commonly-judged questions — skipped)")
        return
    a = [1.0 if ours[q]["judge_correct"] else 0.0 for q in shared]
    b = [1.0 if base[q]["judge_correct"] else 0.0 for q in shared]
    diff, lo, hi = bootstrap_diff_ci(a, b)
    sig = "significant" if (lo > 0 or hi < 0) else "NOT significant"
    print(f"  ours:           {_judge_acc(results_by_method[ours_key]):.4f}")
    print(f"  best baseline:  {best_name}  {best_acc:.4f}")
    print(f"  diff (paired n={len(shared)}): {diff:+.4f}  95% CI {fmt_ci(lo, hi)}  [{sig}]")


def run_cost(usage_path: Path) -> tuple[float, float]:
    """Return ``(total_dollars, total_llm_seconds)`` from a run's token log.

    ``total_llm_seconds`` is the wall-clock time spent inside LLM calls
    (the dominant time cost and the one that differs across methods).
    Returns ``(0.0, 0.0)`` if the log is missing or unreadable.
    """
    try:
        records = attributor.load(usage_path)
        if not records:
            return 0.0, 0.0
        s = attributor.summary(records)
        return float(s["total_dollars"]), float(s["total_latency_ms"]) / 1000.0
    except (FileNotFoundError, KeyError, ValueError):
        return 0.0, 0.0


def report(
    results: list[dict],
    results_path: Path,
    usage_path: Path,
    method: str = "costrag",
) -> None:
    """Print a per-run console summary."""
    if not results:
        print(f"[{method}] no results produced")
        return
    # Errored queries (the runner raised) are NOT answered-but-wrong;
    # folding their F1=0 into the quality mean understates real quality.
    errored_results = [r for r in results if r.get("errored")]
    scored = [r for r in results if not r.get("errored")]

    by_cat: dict[int, list[float]] = defaultdict(list)
    for r in scored:
        by_cat[r["category"]].append(r["token_f1"])
    overall = sum(r["token_f1"] for r in scored) / len(scored) if scored else 0.0
    abstained = sum(1 for r in scored if r["abstained"])

    print(f"\n=== {method} — LoCoMo replay ===")
    print(f"queries:   {len(results)}")
    print(f"errored:   {len(errored_results)} (excluded from metric means)")
    print(f"scored:    {len(scored)}")
    print(f"abstained: {abstained}")

    # Primary metric: LLM-judge accuracy (EVAL.md §5). Computed over rows
    # with a valid verdict — errored/empty predictions are judged incorrect
    # (not skipped); only rows whose judge CALL failed are excluded.
    judged = [r for r in results if isinstance(r.get("judge_correct"), bool)]
    if judged:
        unjudged = len(results) - len(judged)
        jvals = [1.0 if r["judge_correct"] else 0.0 for r in judged]
        lo, hi = bootstrap_ci(jvals)
        suffix = f"  ({unjudged} un-judged, excluded)" if unjudged else ""
        print(f"PRIMARY  judge accuracy: {statistics.fmean(jvals):.4f}  "
              f"95% CI {fmt_ci(lo, hi)}  n={len(judged)}{suffix}")
        jby_cat: dict[int, list[float]] = defaultdict(list)
        for r in judged:
            jby_cat[r["category"]].append(1.0 if r["judge_correct"] else 0.0)
        for cat in sorted(jby_cat):
            v = jby_cat[cat]
            name = _CATEGORY_NAMES.get(cat, str(cat))
            print(f"  judge acc cat {cat} ({name}): n={len(v):4d}  "
                  f"{statistics.fmean(v):.4f}")

    print(f"overall token-F1:  {overall:.4f}  (secondary)")
    for key, label in (
        ("exact_match", "exact-match"),
        ("rouge_l", "ROUGE-L    "),
        ("rouge_2", "ROUGE-2    "),
        ("bert_f1", "BERT-F1    "),
        ("sbert_sim", "SBERT-sim  "),
    ):
        m = mean([r.get(key) for r in scored])
        print(f"overall {label}: {fmt(m)}")
    for cat in sorted(by_cat):
        v = by_cat[cat]
        print(f"  category {cat}: n={len(v):4d}  token-F1={sum(v) / len(v):.4f}")
    total_cost, total_llm_s = run_cost(usage_path)
    n = len(results)
    print(f"cost: ${total_cost:.4f} (${total_cost / n:.4f}/q)  " if n else "cost: $0", end="")
    print(
        f"LLM latency: {total_llm_s / n:.2f}s/query "
        f"(mean sum of in-call API durations per query)"
        if n
        else ""
    )
    print(f"results:   {results_path}")
    print(f"token log: {usage_path}")


# Cumulative summary table: one row appended per run, for cross-run /
# cross-method comparison. Lives at a fixed path (runs/summary_table.md)
# so every run lands in the same table. The "Method" column distinguishes
# baseline / amem / costrag rows.
_SUMMARY_COLUMNS = [
    "Timestamp",
    "Backbone",
    "Method",
    "Model",
    "L_max",
    "Queries",
    "Scored",
    "Abstain",
    "Error",
    "Judge Acc",
    "Judge Acc 95%CI",
    *[f"{name} JAcc" for name in _CATEGORY_NAMES.values()],
    "Overall F1",
    *[f"{name} F1" for name in _CATEGORY_NAMES.values()],
    "EM",
    "ROUGE-L",
    "ROUGE-2",
    "BERT-F1",
    "SBERT-Sim",
    "Cost $",
    "$/Query",
    "LLM Latency/Q (s)",
    "Results",
]


# Compact table: a narrow, paper-facing view kept alongside the full
# summary table. Same one-row-per-run model, but only the core metrics
# (primary judge accuracy + headline cost/latency + per-category ROUGE-L)
# so the headline comparison is readable at a glance.
_COMPACT_COLUMNS = [
    "Timestamp",
    "Backbone",
    "Method",
    "Model",
    "Judge Acc",
    "Judge Acc 95%CI",
    "Overall F1",
    "$/Query",
    "LLM Latency/Q (s)",
    "Multi-Hop ROUGE-L",
    "Temporal ROUGE-L",
    "Open-Domain ROUGE-L",
    "Adversarial ROUGE-L",
]

# Per-category ROUGE-L columns of the compact table (LoCoMo category id ->
# column label). Single-Hop (category 4) is intentionally omitted to keep
# the compact table narrow.
_COMPACT_CATEGORIES: dict[int, str] = {
    1: "Multi-Hop",
    2: "Temporal",
    3: "Open-Domain",
    5: "Adversarial",
}


def write_summary_table(
    results: list[dict],
    *,
    method: str,
    model: str,
    l_max: int,
    stamp: str,
    results_path: Path,
    usage_path: Path,
    backbone: str = "-",
    table_path: Path | None = None,
) -> Path:
    """Append one row summarizing this run to ``runs/summary_table.md``.

    The primary metric is LLM-judge accuracy (overall + per category + a 95%
    bootstrap CI); token-F1 / ROUGE / BERT are kept as secondary columns.

    ``table_path`` defaults to the fixed ``<repo>/runs/summary_table.md``;
    tests pass a tmp path. If the file exists with a header that does not
    match the current schema, it is rebuilt from scratch.
    """
    if table_path is None:
        table_path = _REPO_ROOT / "runs" / "summary_table.md"
    table_path.parent.mkdir(parents=True, exist_ok=True)

    scored = [r for r in results if not r.get("errored")]
    errored = [r for r in results if r.get("errored")]
    abstained = sum(1 for r in scored if r.get("abstained"))

    f1s = [r["token_f1"] for r in scored]
    overall = statistics.mean(f1s) if f1s else 0.0

    # Primary metric: judge accuracy over rows with a valid verdict
    # (errored/empty predictions are judged incorrect; only rows whose judge
    # CALL failed are excluded).
    judge_acc, judge_ci, _ = _judge_stats(results)

    jby_cat: dict[int, list[float]] = defaultdict(list)
    for r in results:
        if isinstance(r.get("judge_correct"), bool):
            jby_cat[r["category"]].append(1.0 if r["judge_correct"] else 0.0)

    # Per-category token-F1 over scored rows (errored rows excluded — the
    # same split as Overall F1; see METRICS.md §2). These columns are the
    # deterministic cross-check of the per-category judge-accuracy columns,
    # and are the figures directly comparable to A-MEM's per-category F1
    # table (A-MEM Table 6 reports per-category F1 / BLEU-1).
    fby_cat: dict[int, list[float]] = defaultdict(list)
    for r in scored:
        fby_cat[r["category"]].append(r["token_f1"])

    total_cost, total_llm_s = run_cost(usage_path)
    n = len(results)
    cost_per_q = total_cost / n if n else 0.0
    llm_s_per_q = total_llm_s / n if n else 0.0

    def jcat_cell(cat: int) -> str:
        vals = jby_cat.get(cat)
        return f"{statistics.fmean(vals):.4f}" if vals else "-"

    def fcat_cell(cat: int) -> str:
        vals = fby_cat.get(cat)
        return f"{statistics.fmean(vals):.4f}" if vals else "-"

    row = [
        stamp,
        backbone,
        _method_cell(method),
        model,
        str(l_max),
        str(len(results)),
        str(len(scored)),
        str(abstained),
        str(len(errored)),
        f"{judge_acc:.4f}" if judge_acc is not None else "-",
        fmt_ci(*judge_ci) if judge_ci is not None else "-",
        *[jcat_cell(c) for c in _CATEGORY_NAMES],
        f"{overall:.4f}",
        *[fcat_cell(c) for c in _CATEGORY_NAMES],
        fmt(mean([r.get("exact_match") for r in scored])),
        fmt(mean([r.get("rouge_l") for r in scored])),
        fmt(mean([r.get("rouge_2") for r in scored])),
        fmt(mean([r.get("bert_f1") for r in scored])),
        fmt(mean([r.get("sbert_sim") for r in scored])),
        f"${total_cost:.4f}",
        f"${cost_per_q:.4f}",
        f"{llm_s_per_q:.2f}",
        results_path.name,
    ]
    return _write_table(table_path, _SUMMARY_COLUMNS, row)


def write_compact_table(
    results: list[dict],
    *,
    method: str,
    model: str,
    stamp: str,
    usage_path: Path,
    backbone: str = "-",
    table_path: Path | None = None,
) -> Path:
    """Append one row to the compact table (``runs/summary_compact.md``).

    The compact table is the narrow, paper-facing companion of the full
    ``summary_table.md``: it keeps only the core metrics — primary LLM-judge
    accuracy (+95% CI), token-F1, ``$/query``, per-query LLM latency, and
    per-category ROUGE-L. See ``METRICS.md`` for column definitions.

    ``table_path`` defaults to the fixed ``<repo>/runs/summary_compact.md``;
    callers pass a local path for smoke runs (and tests a tmp path).
    """
    if table_path is None:
        table_path = _REPO_ROOT / "runs" / "summary_compact.md"

    scored = [r for r in results if not r.get("errored")]

    f1s = [r["token_f1"] for r in scored]
    overall = statistics.mean(f1s) if f1s else 0.0

    judge_acc, judge_ci, _ = _judge_stats(results)

    total_cost, total_llm_s = run_cost(usage_path)
    n = len(results)
    cost_per_q = total_cost / n if n else 0.0
    llm_s_per_q = total_llm_s / n if n else 0.0

    # Per-category ROUGE-L over scored rows.
    rouge_by_cat: dict[int, list[float]] = defaultdict(list)
    for r in scored:
        rouge_by_cat[r["category"]].append(r.get("rouge_l"))

    row = [
        stamp,
        backbone,
        _method_cell(method),
        model,
        f"{judge_acc:.4f}" if judge_acc is not None else "-",
        fmt_ci(*judge_ci) if judge_ci is not None else "-",
        f"{overall:.4f}",
        f"${cost_per_q:.4f}",
        f"{llm_s_per_q:.2f}",
        *[fmt(mean(rouge_by_cat.get(c, []))) for c in _COMPACT_CATEGORIES],
    ]
    return _write_table(table_path, _COMPACT_COLUMNS, row)
