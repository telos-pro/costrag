"""LoCoMo end-to-end replay — the P1 wiring milestone.

Builds the full CostRAG pipeline on LoCoMo and runs it:

    load conversations
      -> per conversation: ingest turns into a MemoryStore
      -> per QA: CostRAGController.answer -> score -> aggregate

Writes a per-question results JSONL and the instrumented token log, and
appends one row (Method="costrag") to ``runs/summary_table.md``.

Cost note: ingest issues one metadata LLM call per turn; a full LoCoMo
conversation is ~400 turns. Use ``--limit`` / ``--turn-limit`` /
``--qa-limit`` for a cheap smoke run before the full sweep, e.g.::

    python -m costrag.experiments.replay_locomo \\
        --limit 1 --turn-limit 30 --qa-limit 5

For the baseline / A-mem / ours head-to-head, see ``compare_methods.py``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from costrag.backends.embedder import SentenceTransformerEmbedder
from costrag.backends.openai_client import OpenAIClient
from costrag.controller.loop import CostRAGController
from costrag.core.gate import ScoreGate
from costrag.core.lifecycle import MaterializationScheduler
from costrag.data.locomo_loader import load_locomo
from costrag.experiments import _replay_common as common
from costrag.index.memory import MemoryStore
from costrag.instrumentation.stage_tag import query_context
from costrag.instrumentation.token_log import TokenLog


def main() -> None:
    ap = argparse.ArgumentParser(description="LoCoMo end-to-end replay (CostRAG)")
    ap.add_argument("--dataset", default=None, help="LoCoMo JSON (default: bundled locomo10)")
    ap.add_argument("--model", default="gpt-4o-mini", help="LLM model for all stages")
    ap.add_argument("--embed-model", default="all-MiniLM-L6-v2")
    ap.add_argument("--limit", type=int, default=None, help="max conversations")
    ap.add_argument("--turn-limit", type=int, default=None, help="max turns ingested / conversation")
    ap.add_argument("--qa-limit", type=int, default=None, help="max QA / conversation")
    ap.add_argument("--l-max", type=int, default=3, help="controller loop budget")
    ap.add_argument("--out", default="runs/locomo")
    args = ap.parse_args()

    common.load_env()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    token_log = TokenLog(out_dir / f"usage-{stamp}.jsonl")
    results_path = out_dir / f"results-{stamp}.jsonl"

    embedder = SentenceTransformerEmbedder(args.embed_model)
    # One instrumented client for every stage — write, planner, generator.
    llm = OpenAIClient(model=args.model, token_log=token_log)

    conversations = load_locomo(args.dataset)
    if args.limit is not None:
        conversations = conversations[: args.limit]

    results: list[dict] = []
    with open(results_path, "w", encoding="utf-8") as rf:
        for conv in conversations:
            # --- ingest the conversation into a fresh memory store ---
            store = MemoryStore(embedder=embedder, llm=llm)
            turns = (
                conv.turns[: args.turn_limit]
                if args.turn_limit is not None
                else conv.turns
            )
            print(f"[conv {conv.conv_id}] ingesting {len(turns)} turns ...")
            n_turns = len(turns)
            for i, turn in enumerate(turns):
                # Give each turn a strictly increasing timestamp. Using
                # float(session_id) alone collapses every turn in a
                # session to one instant; offsetting by i/n_turns keeps
                # turns ordered both within and across sessions (turns
                # are already flattened in session order).
                with query_context("__ingest__"):
                    store.ingest(
                        turn.memory_text(),
                        time=float(turn.session_id) + i / max(n_turns, 1),
                        note_id=f"{conv.conv_id}_t{i}",
                    )

            # --- controller over this conversation's QA bank ---
            controller = CostRAGController(
                index=store,
                planner_llm=llm,
                generator_llm=llm,
                gate=ScoreGate(),
                scheduler=MaterializationScheduler(llm=llm),
                l_max=args.l_max,
            )
            qa_items = (
                conv.qa[: args.qa_limit]
                if args.qa_limit is not None
                else conv.qa
            )
            print(f"[conv {conv.conv_id}] answering {len(qa_items)} questions ...")
            for qa in qa_items:
                errored = False
                try:
                    out = controller.answer(qa.question, qa.qa_id)
                    prediction = out["answer"]
                    abstained = out["trajectory"].abstained
                    error = None
                except Exception as exc:  # keep a long run alive on transient errors
                    prediction, abstained, error = "", False, repr(exc)
                    errored = True
                    print(f"  [{qa.qa_id}] ERROR: {exc}")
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
    common.report(results, results_path, token_log.path, method="ours")
    table_path = common.write_summary_table(
        results,
        method="ours",
        model=args.model,
        l_max=args.l_max,
        stamp=stamp,
        results_path=results_path,
        usage_path=token_log.path,
    )
    compact_path = common.write_compact_table(
        results,
        method="ours",
        model=args.model,
        stamp=stamp,
        usage_path=token_log.path,
    )
    print(f"summary:   {table_path}")
    print(f"compact:   {compact_path}")


if __name__ == "__main__":
    main()
