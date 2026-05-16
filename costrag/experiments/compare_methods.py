"""Head-to-head method comparison on LoCoMo.

Runs three QA methods under one protocol, one metric set, and one cost
accounting, appending one ``runs/summary_table.md`` row per method:

* ``baseline`` — naive RAG (flat dense top-k + single generation).
* ``amem``     — A-MEM agentic memory (vendored from ``references/A-mem``).
* ``ours``     — the full CostRAG TAME controller pipeline.

Every method's LLM calls go through the instrumented ``OpenAIClient`` /
``TokenLog``, so absolute tokens and dollars are directly comparable.

Cheap smoke (a few cents on gpt-4o-mini)::

    python -m costrag.experiments.compare_methods \\
        --limit 1 --turn-limit 30 --qa-limit 5
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from costrag.backends.embedder import SentenceTransformerEmbedder
from costrag.backends.openai_client import OpenAIClient
from costrag.baselines.amem_adapter import AMem
from costrag.baselines.naive_rag import NaiveRAG
from costrag.controller.loop import TAMEController
from costrag.core.gate import ScoreGate
from costrag.core.lifecycle import MaterializationScheduler
from costrag.data.locomo_loader import load_locomo
from costrag.experiments import _replay_common as common
from costrag.index.memory import MemoryStore
from costrag.instrumentation.stage_tag import query_context
from costrag.instrumentation.token_log import TokenLog

_METHODS = ("baseline", "amem", "ours")


class _OursRunner:
    """Thin uniform wrapper over ``TAMEController`` so the driver loop can
    treat all three methods identically (``.answer(question, qa_id)``)."""

    def __init__(self, controller: TAMEController) -> None:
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
        # Tag ingest LLM calls under a fixed bucket so cost attribution is
        # uniform across methods (baseline ingest is LLM-free; amem/ours
        # ingest issues metadata/evolution calls).
        with query_context("__ingest__"):
            store.ingest(
                turn.memory_text(),
                time=float(turn.session_id) + i / max(n, 1),
                note_id=f"{conv.conv_id}_t{i}",
            )
    return store


def _build_runner(method: str, conv, llm, embedder, args):
    """Build the per-conversation runner for one method (already ingested)."""
    if method == "baseline":
        runner = NaiveRAG(llm, embedder, top_k=args.top_k)
        runner.ingest(conv, args.turn_limit)
        return runner
    if method == "amem":
        runner = AMem(llm, top_k=args.top_k, model_name=args.embed_model)
        runner.ingest(conv, args.turn_limit)
        return runner
    if method == "ours":
        store = _ingest_memory_store(conv, embedder, llm, args.turn_limit)
        controller = TAMEController(
            index=store,
            planner_llm=llm,
            generator_llm=llm,
            gate=ScoreGate(),
            scheduler=MaterializationScheduler(llm=llm),
            l_max=args.l_max,
        )
        return _OursRunner(controller)
    raise ValueError(f"unknown method: {method!r}")


def _run_one_method(method, conversations, args, embedder, out_dir, stamp):
    """Run one method over the LoCoMo subset. Returns (results, rp, up)."""
    token_log = TokenLog(out_dir / f"usage-{method}-{stamp}.jsonl")
    results_path = out_dir / f"results-{method}-{stamp}.jsonl"
    llm = OpenAIClient(model=args.model, token_log=token_log)

    results: list[dict] = []
    with open(results_path, "w", encoding="utf-8") as rf:
        for conv in conversations:
            print(f"[{method}] [conv {conv.conv_id}] ingesting ...")
            runner = _build_runner(method, conv, llm, embedder, args)
            qa_items = (
                conv.qa[: args.qa_limit] if args.qa_limit is not None else conv.qa
            )
            print(f"[{method}] [conv {conv.conv_id}] answering {len(qa_items)} q ...")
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
                    print(f"  [{method}] [{qa.qa_id}] ERROR: {exc}")
                rec = common.score_prediction(prediction, qa, embedder)
                rec.update(
                    qa_id=qa.qa_id,
                    conv_id=conv.conv_id,
                    category=qa.category,
                    question=qa.question,
                    gold=qa.answer,
                    prediction=prediction,
                    abstained=abstained,
                    errored=errored,
                    error=error,
                )
                rf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                rf.flush()
                results.append(rec)
    token_log.close()
    return results, results_path, token_log.path


def main() -> None:
    ap = argparse.ArgumentParser(description="LoCoMo 3-method comparison (CostRAG)")
    ap.add_argument("--dataset", default=None, help="LoCoMo JSON (default: bundled locomo10)")
    ap.add_argument("--model", default="gpt-4o-mini", help="LLM model for all stages")
    ap.add_argument("--embed-model", default="all-MiniLM-L6-v2")
    ap.add_argument("--limit", type=int, default=None, help="max conversations")
    ap.add_argument("--turn-limit", type=int, default=None, help="max turns / conversation")
    ap.add_argument("--qa-limit", type=int, default=None, help="max QA / conversation")
    ap.add_argument("--l-max", type=int, default=3, help="controller loop budget (ours)")
    ap.add_argument("--top-k", type=int, default=10, help="retrieval top-k (baseline/amem)")
    ap.add_argument(
        "--methods",
        default=",".join(_METHODS),
        help="comma-separated subset of: baseline,amem,ours",
    )
    ap.add_argument("--out", default="runs/compare")
    args = ap.parse_args()

    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    for m in methods:
        if m not in _METHODS:
            raise SystemExit(f"unknown method {m!r}; choose from {_METHODS}")

    common.load_env()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")

    # One shared embedder for metric scoring (A-MEM builds its own internally).
    embedder = SentenceTransformerEmbedder(args.embed_model)

    conversations = load_locomo(args.dataset)
    if args.limit is not None:
        conversations = conversations[: args.limit]

    table_path: Path | None = None
    for method in methods:
        results, rp, up = _run_one_method(
            method, conversations, args, embedder, out_dir, stamp
        )
        common.report(results, rp, up, method=method)
        table_path = common.write_summary_table(
            results,
            method=method,
            model=args.model,
            l_max=args.l_max if method == "ours" else 0,
            stamp=stamp,
            results_path=rp,
            usage_path=up,
        )

    if table_path is not None:
        print(f"\nsummary:   {table_path}")


if __name__ == "__main__":
    main()
