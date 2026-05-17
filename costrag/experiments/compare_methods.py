"""Head-to-head method comparison on LoCoMo (larger-scale protocol).

Runs six QA methods under one protocol, one metric set, and one cost
accounting, appending one ``runs/summary_table.md`` row per method:

* ``naive-rag``  — pure dense (embedding-only) top-k retrieval + generation.
* ``hybrid-rag`` — CostRAG's two-channel (semantic+keyword) retriever, no
  controller — the controller ablation of "ours".
* ``amem``       — A-MEM agentic memory (vendored from ``references/A-mem``).
* ``memgpt``     — MemGPT paged-virtual-context memory.
* ``memorybank`` — MemoryBank hierarchical summarized memory.
* ``ours``       — the full CostRAG controller pipeline.

Larger-scale design (see ``runs/`` plan):

* **Full ``locomo10``** — every conversation, no subsampling (drop
  ``--conv-index``). Removes the single-conversation cherry-picking critique.
* **(method × conversation) parallelism** — all units are independent and
  run concurrently; one failing unit loses only that conversation.
* **``--backbone {gpt-4o-mini,deepseek}``** — two pricing tiers.
* **LLM-judge accuracy** — the pre-registered primary metric (``EVAL.md`` §5),
  with a fixed ``gpt-4o`` judge, cached on disk; token-F1 stays as secondary.
* **``--resume``** — skip (method, conversation) units already completed for
  the given ``--stamp``.

Cheap smoke (a few cents)::

    python -m costrag.experiments.compare_methods \\
        --conv-index 8 --turn-limit 30 --qa-limit 5
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from costrag.backends.embedder import SentenceTransformerEmbedder
from costrag.backends.openai_client import OpenAIClient
from costrag.baselines.amem_adapter import AMem
from costrag.baselines.memgpt_adapter import MemGPT
from costrag.baselines.memorybank_adapter import MemoryBank
from costrag.baselines.rag import DenseRAG, HybridRAG
from costrag.controller.loop import CostRAGController
from costrag.core.gate import ScoreGate
from costrag.core.lifecycle import MaterializationScheduler
from costrag.data.eval import bert_f1
from costrag.data.locomo_loader import load_locomo
from costrag.eval.judge import JUDGE_MODEL, LLMJudge, assert_distinct
from costrag.experiments import _replay_common as common
from costrag.index.memory import MemoryStore
from costrag.instrumentation.stage_tag import query_context
from costrag.instrumentation.token_log import TokenLog

_METHODS = ("naive-rag", "hybrid-rag", "amem", "memgpt", "memorybank", "ours")

# Two pricing tiers. DeepSeek is OpenAI-compatible, so the same
# OpenAIClient drives it via base_url + api_model (DESIGN §7.3).
_BACKBONES: dict[str, dict] = {
    "gpt-4o-mini": {
        "model": "gpt-4o-mini",
        "api_model": "gpt-4o-mini",
        "base_url": None,
        "key_env": "OPENAI_API_KEY",
    },
    "deepseek": {
        "model": "deepseek-v3-2",
        "api_model": "deepseek-chat",
        "base_url": "https://api.deepseek.com",
        "key_env": "DEEPSEEK_API_KEY",
    },
}


class _OursRunner:
    """Thin uniform wrapper over ``CostRAGController`` so the driver loop can
    treat all methods identically (``.answer(question, qa_id)``)."""

    def __init__(self, controller: CostRAGController) -> None:
        self.controller = controller

    def answer(self, question: str, qa_id: str) -> dict:
        out = self.controller.answer(question, qa_id)
        return {"answer": out["answer"], "abstained": out["trajectory"].abstained}


def _ingest_memory_store(conv, embedder, llm, turn_limit) -> MemoryStore:
    """Ingest a conversation into a CostRAG MemoryStore (metadata ON)."""
    store = MemoryStore(embedder=embedder, llm=llm)
    turns = conv.turns[:turn_limit] if turn_limit is not None else conv.turns
    n = len(turns)
    for i, turn in enumerate(turns):
        with query_context("__ingest__"):
            store.ingest(
                turn.memory_text(),
                time=float(turn.session_id) + i / max(n, 1),
                note_id=f"{conv.conv_id}_t{i}",
            )
    return store


def _build_runner(method: str, conv, llm, embedder, args):
    """Build the per-conversation runner for one method (already ingested)."""
    if method == "naive-rag":
        runner = DenseRAG(llm, embedder, top_k=args.top_k)
        runner.ingest(conv, args.turn_limit)
        return runner
    if method == "hybrid-rag":
        runner = HybridRAG(llm, embedder, top_k=args.top_k)
        runner.ingest(conv, args.turn_limit)
        return runner
    if method == "amem":
        runner = AMem(llm, top_k=args.top_k, model_name=args.embed_model)
        runner.ingest(conv, args.turn_limit)
        return runner
    if method == "memgpt":
        runner = MemGPT(llm, embedder, top_k=args.top_k)
        runner.ingest(conv, args.turn_limit)
        return runner
    if method == "memorybank":
        runner = MemoryBank(llm, embedder, top_k=args.top_k)
        runner.ingest(conv, args.turn_limit)
        return runner
    if method == "ours":
        store = _ingest_memory_store(conv, embedder, llm, args.turn_limit)
        controller = CostRAGController(
            index=store,
            planner_llm=llm,
            generator_llm=llm,
            gate=ScoreGate(),
            scheduler=MaterializationScheduler(llm=llm),
            l_max=args.l_max,
        )
        return _OursRunner(controller)
    raise ValueError(f"unknown method: {method!r}")


def _qa_items(conv, args) -> list:
    return conv.qa[: args.qa_limit] if args.qa_limit is not None else conv.qa


def _unit_paths(out_dir: Path, method: str, conv_id: str, stamp: str):
    return (
        out_dir / f"results-{method}-c{conv_id}-{stamp}.jsonl",
        out_dir / f"usage-{method}-c{conv_id}-{stamp}.jsonl",
    )


def _run_one_unit(method, conv, args, out_dir, stamp, backbone):
    """Run one (method, conversation) unit. Returns (method, conv_id, results,
    results_path, usage_path).

    Self-contained and thread-safe: own ``TokenLog``, ``OpenAIClient`` and
    scoring ``Embedder``; stage tags / query ids are thread-local.
    """
    conv_id = str(conv.conv_id)
    results_path, usage_path = _unit_paths(out_dir, method, conv_id, stamp)
    qa_items = _qa_items(conv, args)

    # --resume: a unit whose result file is complete is skipped and reloaded.
    if args.resume and results_path.exists() and usage_path.exists():
        rows = [
            json.loads(ln)
            for ln in results_path.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        if len(rows) >= len(qa_items):
            print(f"[{method}][conv {conv_id}] resume: skip ({len(rows)} rows)")
            return method, conv_id, rows, results_path, usage_path

    bk = _BACKBONES[backbone]
    token_log = TokenLog(usage_path)
    llm = OpenAIClient(
        model=bk["model"],
        token_log=token_log,
        api_model=bk["api_model"],
        base_url=bk["base_url"],
        api_key=os.getenv(bk["key_env"]),
    )
    embedder = SentenceTransformerEmbedder(args.embed_model)

    results: list[dict] = []
    print(f"[{method}][conv {conv_id}] ingesting ...")
    runner = _build_runner(method, conv, llm, embedder, args)
    print(f"[{method}][conv {conv_id}] answering {len(qa_items)} q ...")
    with open(results_path, "w", encoding="utf-8") as rf:
        for qa in qa_items:
            errored = False
            try:
                with query_context(qa.qa_id):
                    out = runner.answer(qa.question, qa.qa_id)
                prediction = out["answer"]
                abstained = out.get("abstained", False)
                error = None
            except Exception as exc:  # keep the run alive on transient errors
                prediction, abstained, error = "", False, repr(exc)
                errored = True
                print(f"  [{method}][{qa.qa_id}] ERROR: {exc}")
            rec = common.score_prediction(prediction, qa, embedder)
            rec.update(
                qa_id=qa.qa_id,
                conv_id=conv_id,
                category=qa.category,
                question=qa.question,
                gold=qa.answer,
                references=qa.references,
                prediction=prediction,
                abstained=abstained,
                errored=errored,
                error=error,
            )
            rf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            rf.flush()
            results.append(rec)
    token_log.close()
    print(f"[{method}][conv {conv_id}] done ({len(results)} q).")
    return method, conv_id, results, results_path, usage_path


def _merge_method(method, units, out_dir, stamp):
    """Concatenate a method's per-(conv) result/usage files into merged files.

    Returns (merged_results, merged_results_path, merged_usage_path). The
    merged result file is rewritten later with judge verdicts included.
    """
    merged_results: list[dict] = []
    for _cid, rows, _rp, _up in units:
        merged_results.extend(rows)
    merged_rp = out_dir / f"results-{method}-{stamp}.jsonl"
    merged_up = out_dir / f"usage-{method}-{stamp}.jsonl"
    with open(merged_up, "w", encoding="utf-8") as uf:
        for _cid, _rows, _rp, up in units:
            if up.exists():
                uf.write(up.read_text(encoding="utf-8"))
    return merged_results, merged_rp, merged_up


def main() -> None:
    ap = argparse.ArgumentParser(description="LoCoMo 6-method comparison (CostRAG)")
    ap.add_argument("--dataset", default=None, help="LoCoMo JSON (default: bundled locomo10)")
    ap.add_argument(
        "--backbone",
        default="gpt-4o-mini",
        choices=sorted(_BACKBONES),
        help="generator/planner pricing tier",
    )
    ap.add_argument("--embed-model", default="all-MiniLM-L6-v2")
    ap.add_argument("--limit", type=int, default=None, help="max conversations")
    ap.add_argument(
        "--conv-index",
        type=str,
        default=None,
        help="run only these conversation indices (0-based, comma-separated). "
        "Omit to run the FULL locomo10 set.",
    )
    ap.add_argument("--turn-limit", type=int, default=None, help="max turns / conversation")
    ap.add_argument("--qa-limit", type=int, default=None, help="max QA / conversation")
    ap.add_argument("--l-max", type=int, default=3, help="controller loop budget (ours)")
    ap.add_argument("--top-k", type=int, default=10, help="retrieval top-k (rag/amem)")
    ap.add_argument(
        "--methods",
        default=",".join(_METHODS),
        help=f"comma-separated subset of: {','.join(_METHODS)}",
    )
    ap.add_argument(
        "--workers",
        type=int,
        default=0,
        help="parallel (method×conv) units (0 = auto: min(units, 16))",
    )
    ap.add_argument("--stamp", default=None, help="run id (default: timestamp); reuse with --resume")
    ap.add_argument(
        "--resume",
        action="store_true",
        help="skip (method, conversation) units already complete for --stamp",
    )
    ap.add_argument("--judge-workers", type=int, default=16, help="parallel judge calls")
    ap.add_argument("--out", default="runs/compare")
    args = ap.parse_args()

    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    for m in methods:
        if m not in _METHODS:
            raise SystemExit(f"unknown method {m!r}; choose from {_METHODS}")

    common.load_env()
    bk = _BACKBONES[args.backbone]
    if not os.getenv(bk["key_env"]):
        raise SystemExit(
            f"backbone {args.backbone!r} needs ${bk['key_env']} — add it to .env"
        )
    # Anti-self-preference: the judge must not be the system's generator.
    assert_distinct(JUDGE_MODEL, bk["model"])

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = args.stamp or time.strftime("%Y%m%d-%H%M%S")

    conversations = load_locomo(args.dataset)
    if args.conv_index is not None:
        picked = [int(i) for i in args.conv_index.split(",") if i.strip() != ""]
        n_avail = len(conversations)
        for i in picked:
            if not 0 <= i < n_avail:
                raise SystemExit(f"--conv-index {i} out of range [0, {n_avail})")
        conversations = [conversations[i] for i in picked]
    if args.limit is not None:
        conversations = conversations[: args.limit]

    total_qa = sum(len(_qa_items(c, args)) for c in conversations)
    print(
        f"backbone={args.backbone} ({bk['model']})  stamp={stamp}\n"
        f"{len(methods)} methods × {len(conversations)} conversations = "
        f"{len(methods) * len(conversations)} units, {total_qa} QA/method"
    )

    # Pre-warm the BERTScore model once, single-threaded (lazy process-global
    # scorer would otherwise race across worker threads).
    bert_f1("warm", ["up"])

    # All (method, conversation) units are independent — each builds a fresh
    # runner and its own instrumentation. Run them concurrently.
    units = [(m, conv) for m in methods for conv in conversations]
    workers = args.workers if args.workers > 0 else min(len(units), 16)
    unit_results: dict[tuple[str, str], tuple] = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(_run_one_unit, m, conv, args, out_dir, stamp, args.backbone): (
                m,
                str(conv.conv_id),
            )
            for m, conv in units
        }
        for fut in as_completed(futures):
            m, cid = futures[fut]
            try:
                method, conv_id, rows, rp, up = fut.result()
                unit_results[(method, conv_id)] = (conv_id, rows, rp, up)
            except Exception as exc:  # one unit failing must not sink the rest
                print(f"[{m}][conv {cid}] FAILED: {exc!r}")

    # Build the cached LLM judge (its own TokenLog so judge $ stays off every
    # system's cost).
    judge_log = TokenLog(out_dir / f"usage-judge-{stamp}.jsonl")
    judge_llm = OpenAIClient(
        model=JUDGE_MODEL,
        token_log=judge_log,
        api_key=os.getenv("OPENAI_API_KEY"),
        default_temperature=0.0,
    )
    judge = LLMJudge(judge_llm, out_dir / "judge_cache.jsonl")

    # Merge per-conversation units, judge, report, append a summary row.
    # A truncated run (--qa-limit / --turn-limit / partial --conv-index) is a
    # smoke test, not a comparable result: its summary goes to a local
    # <out>/summary_table.md, never the canonical runs/summary_table.md.
    is_smoke = (
        args.qa_limit is not None
        or args.turn_limit is not None
        or args.conv_index is not None
        or args.limit is not None
    )
    summary_dest = (out_dir / "summary_table.md") if is_smoke else None
    compact_dest = (out_dir / "summary_compact.md") if is_smoke else None
    if is_smoke:
        print("(smoke run: summary kept local, not appended to runs/summary_table.md)")
    table_path: Path | None = None
    compact_path: Path | None = None
    results_by_method: dict[str, list[dict]] = {}
    for method in methods:
        method_units = [
            unit_results[(method, str(c.conv_id))]
            for c in conversations
            if (method, str(c.conv_id)) in unit_results
        ]
        if not method_units:
            print(f"[{method}] no units completed — skipped")
            continue
        results, merged_rp, merged_up = _merge_method(
            method, method_units, out_dir, stamp
        )
        common.judge_results(results, judge, workers=args.judge_workers)
        # Rewrite the merged result file now that rows carry judge verdicts.
        with open(merged_rp, "w", encoding="utf-8") as rf:
            for r in results:
                rf.write(json.dumps(r, ensure_ascii=False) + "\n")
        results_by_method[method] = results
        common.report(results, merged_rp, merged_up, method=method)
        table_path = common.write_summary_table(
            results,
            method=method,
            model=bk["model"],
            l_max=args.l_max if method == "ours" else 0,
            stamp=stamp,
            results_path=merged_rp,
            usage_path=merged_up,
            backbone=args.backbone,
            table_path=summary_dest,
        )
        compact_path = common.write_compact_table(
            results,
            method=method,
            model=bk["model"],
            stamp=stamp,
            usage_path=merged_up,
            backbone=args.backbone,
            table_path=compact_dest,
        )

    judge_log.close()
    common.headline_comparison(results_by_method)
    print(f"\njudge LLM calls (cache misses): {judge.calls}")
    if table_path is not None:
        print(f"summary:   {table_path}")
    if compact_path is not None:
        print(f"compact:   {compact_path}")


if __name__ == "__main__":
    main()
