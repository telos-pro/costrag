"""LoCoMo end-to-end replay — the P1 wiring milestone.

Builds the full CostRAG pipeline on LoCoMo and runs it:

    load conversations
      -> per conversation: ingest turns into a MemoryStore
      -> per QA: TAMEController.answer -> score (token-F1) -> aggregate

Writes a per-question results JSONL and the instrumented token log.

Cost note: ingest issues one metadata LLM call per turn; a full LoCoMo
conversation is ~400 turns. Use ``--limit`` / ``--turn-limit`` /
``--qa-limit`` for a cheap smoke run before the full sweep, e.g.::

    python -m costrag.experiments.replay_locomo \\
        --limit 1 --turn-limit 30 --qa-limit 5
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict
from pathlib import Path

from costrag.backends.embedder import SentenceTransformerEmbedder
from costrag.backends.openai_client import OpenAIClient
from costrag.controller.loop import TAMEController
from costrag.core.gate import ScoreGate
from costrag.core.lifecycle import MaterializationScheduler
from costrag.data.eval import token_f1
from costrag.data.locomo_loader import load_locomo
from costrag.index.memory import MemoryStore
from costrag.instrumentation.token_log import TokenLog


def _load_env() -> None:
    """Load costrag/.env into the environment if present (for OPENAI_API_KEY)."""
    env_path = Path(__file__).resolve().parents[2] / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, _, val = line.partition("=")
            os.environ.setdefault(key.strip(), val.strip())


def _report(results: list[dict], results_path: Path, usage_path: Path) -> None:
    if not results:
        print("no results produced")
        return
    by_cat: dict[int, list[float]] = defaultdict(list)
    for r in results:
        by_cat[r["category"]].append(r["token_f1"])
    overall = sum(r["token_f1"] for r in results) / len(results)
    abstained = sum(1 for r in results if r["abstained"])

    print("\n=== LoCoMo replay ===")
    print(f"queries:   {len(results)}")
    print(f"abstained: {abstained}")
    print(f"overall token-F1: {overall:.4f}")
    for cat in sorted(by_cat):
        v = by_cat[cat]
        print(f"  category {cat}: n={len(v):4d}  token-F1={sum(v) / len(v):.4f}")
    print(f"\nresults:   {results_path}")
    print(f"token log: {usage_path}")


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

    _load_env()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    token_log = TokenLog(out_dir / f"usage-{stamp}.jsonl")
    results_path = out_dir / f"results-{stamp}.jsonl"

    embedder = SentenceTransformerEmbedder(args.embed_model)
    # One instrumented client for every stage — write, planner, generator.
    llm = OpenAIClient(model=args.model, token_log=token_log)

    conversations = load_locomo(args.dataset)
    if args.limit:
        conversations = conversations[: args.limit]

    results: list[dict] = []
    with open(results_path, "w", encoding="utf-8") as rf:
        for conv in conversations:
            # --- ingest the conversation into a fresh memory store ---
            store = MemoryStore(embedder=embedder, llm=llm)
            turns = conv.turns[: args.turn_limit] if args.turn_limit else conv.turns
            print(f"[conv {conv.conv_id}] ingesting {len(turns)} turns ...")
            for i, turn in enumerate(turns):
                store.ingest(
                    turn.memory_text(),
                    time=float(turn.session_id),
                    note_id=f"{conv.conv_id}_t{i}",
                )

            # --- controller over this conversation's QA bank ---
            controller = TAMEController(
                index=store,
                planner_llm=llm,
                generator_llm=llm,
                gate=ScoreGate(),
                scheduler=MaterializationScheduler(llm=llm),
                l_max=args.l_max,
            )
            qa_items = conv.qa[: args.qa_limit] if args.qa_limit else conv.qa
            print(f"[conv {conv.conv_id}] answering {len(qa_items)} questions ...")
            for qa in qa_items:
                try:
                    out = controller.answer(qa.question, qa.qa_id)
                    prediction = out["answer"]
                    abstained = out["trajectory"].abstained
                    error = None
                except Exception as exc:  # keep a long run alive on transient errors
                    prediction, abstained, error = "", False, repr(exc)
                    print(f"  [{qa.qa_id}] ERROR: {exc}")
                f1 = token_f1(prediction, qa.references)
                rec = {
                    "qa_id": qa.qa_id,
                    "conv_id": conv.conv_id,
                    "category": qa.category,
                    "question": qa.question,
                    "gold": qa.answer,
                    "prediction": prediction,
                    "token_f1": f1,
                    "abstained": abstained,
                    "error": error,
                }
                rf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                rf.flush()
                results.append(rec)

    token_log.close()
    _report(results, results_path, token_log.path)


if __name__ == "__main__":
    main()
