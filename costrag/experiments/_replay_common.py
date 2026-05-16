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
from pathlib import Path

from costrag.data.eval import bert_f1, exact_match, rouge_2, rouge_l, sbert_sim, token_f1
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
    print(f"overall token-F1:  {overall:.4f}")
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
    print(f"LLM time: {total_llm_s:.1f}s ({total_llm_s / n:.2f}s/q)" if n else "")
    print(f"results:   {results_path}")
    print(f"token log: {usage_path}")


# Cumulative summary table: one row appended per run, for cross-run /
# cross-method comparison. Lives at a fixed path (runs/summary_table.md)
# so every run lands in the same table. The "Method" column distinguishes
# baseline / amem / costrag rows.
_SUMMARY_COLUMNS = [
    "Timestamp",
    "Method",
    "Model",
    "L_max",
    "Queries",
    "Scored",
    "Abstain",
    "Error",
    *[f"{name} F1" for name in _CATEGORY_NAMES.values()],
    "Overall F1",
    "F1 Std",
    "EM",
    "ROUGE-L",
    "ROUGE-2",
    "BERT-F1",
    "SBERT-Sim",
    "Cost $",
    "$/Query",
    "LLM s",
    "LLM s/Q",
    "Results",
]


def write_summary_table(
    results: list[dict],
    *,
    method: str,
    model: str,
    l_max: int,
    stamp: str,
    results_path: Path,
    usage_path: Path,
    table_path: Path | None = None,
) -> Path:
    """Append one row summarizing this run to ``runs/summary_table.md``.

    ``table_path`` defaults to the fixed ``<repo>/runs/summary_table.md``;
    tests pass a tmp path. If the file exists with a header that does not
    match the current schema (e.g. a pre-Method-column table), it is
    rebuilt from scratch — the schema change is intentional and the old
    rows are discarded.
    """
    if table_path is None:
        table_path = _REPO_ROOT / "runs" / "summary_table.md"
    table_path.parent.mkdir(parents=True, exist_ok=True)

    scored = [r for r in results if not r.get("errored")]
    errored = [r for r in results if r.get("errored")]
    abstained = sum(1 for r in scored if r.get("abstained"))

    f1s = [r["token_f1"] for r in scored]
    overall = statistics.mean(f1s) if f1s else 0.0
    f1_std = statistics.stdev(f1s) if len(f1s) > 1 else 0.0

    by_cat: dict[int, list[float]] = defaultdict(list)
    for r in scored:
        by_cat[r["category"]].append(r["token_f1"])

    total_cost, total_llm_s = run_cost(usage_path)
    # $/Query and LLM s/Q use the number of QA actually run as the
    # denominator — NOT the attributor's per-query-bucket figure, which
    # would divide by an extra synthetic "__ingest__" bucket and differ
    # across methods. Keeps the denominator identical (= len(results))
    # for baseline / amem / ours. Both totals include ingest, so a
    # method with heavy ingest (A-MEM) honestly shows a higher s/Q.
    n = len(results)
    cost_per_q = total_cost / n if n else 0.0
    llm_s_per_q = total_llm_s / n if n else 0.0

    def cat_cell(cat: int) -> str:
        vals = by_cat.get(cat)
        return f"{statistics.mean(vals):.4f}" if vals else "-"

    row = [
        stamp,
        method,
        model,
        str(l_max),
        str(len(results)),
        str(len(scored)),
        str(abstained),
        str(len(errored)),
        *[cat_cell(c) for c in _CATEGORY_NAMES],
        f"{overall:.4f}",
        f"{f1_std:.4f}",
        fmt(mean([r.get("exact_match") for r in scored])),
        fmt(mean([r.get("rouge_l") for r in scored])),
        fmt(mean([r.get("rouge_2") for r in scored])),
        fmt(mean([r.get("bert_f1") for r in scored])),
        fmt(mean([r.get("sbert_sim") for r in scored])),
        f"${total_cost:.4f}",
        f"${cost_per_q:.4f}",
        f"{total_llm_s:.1f}",
        f"{llm_s_per_q:.2f}",
        results_path.name,
    ]

    header = "| " + " | ".join(_SUMMARY_COLUMNS) + " |"
    sep = "| " + " | ".join("---" for _ in _SUMMARY_COLUMNS) + " |"
    line = "| " + " | ".join(row) + " |"

    # Append if the file already has a header matching the current schema;
    # otherwise rebuild (new file, or an old table with a stale schema).
    append_to_existing = False
    existing = ""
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
