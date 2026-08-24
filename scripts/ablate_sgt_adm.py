"""SGT × ADM ablation runner.

Runs the four cells that would populate the original Table 4 rows
C4–C7 (everything BELOW the retrieval-stack rows B0/B1 in the current
paper):

    C4 = no SGT, no ADM   (un-gated controller, eager link mat)
    C5 = SGT,   no ADM   (gate + eager link mat)
    C6 = no SGT, ADM      (un-gated controller + lazy link mat)
    C7 = SGT,   ADM       (full CostRAG; baseline)

Two reviewer-facing controls isolate the remaining alternatives:

    bootstrap = G1 only, ADM   (native first read, planner thereafter)
    no-links  = SGT, no links  (never run or consume link judgments)

The script is deliberately self-contained: it does NOT modify
``compare_methods.py``. It re-uses the same backbone tables, the same
LoCoMo loader, the same instrumented OpenAIClient + TokenLog, the same
LLM judge, and writes results to ``runs/compare/<stamp>-ablation/``
in the same per-method file layout so the existing analysis CLI
keeps working.

Usage
-----
::

    python scripts/ablate_sgt_adm.py \\
        --backbone deepseek-v4-flash \\
        --configs bootstrap,no-links \\
        --workers 10

To skip C7 if you already have its data in ``compare/latest``:

    --configs c4,c5,c6

Each config writes:
    runs/compare/<stamp>-ablation/results-ours-<config>.jsonl
    runs/compare/<stamp>-ablation/usage-ours-<config>.jsonl

Records carry the same fields as ``compare_methods.py`` plus the
trajectory-dump fields (``gate_rule_counts``, ``n_rounds``,
``n_planner_calls``) added by the recent patch.

Cost estimate on DS-V4-Flash (1,986 queries / 10 conversations)
---------------------------------------------------------------
    C4 (no SGT + no ADM)   eager links + always-planner ≈ \\$2.50 / ~80 min
    C5 (SGT + no ADM)      eager links + gated planner ≈ \\$2.20 / ~75 min
    C6 (no SGT + ADM)      lazy links  + always-planner ≈ \\$2.00 / ~70 min
    C7 (SGT + ADM)         lazy links  + gated planner   ≈ \\$1.59 / ~60 min
                           ──────────────────────────────────────────────
    Total (all four)                                    ≈ \\$8 / ~5 h walltime

Sequence the four runs (``--configs c4 c5 c6 c7`` in turn) to keep
peak concurrency at 10 workers (one per LoCoMo conversation).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Sequence

# Reuse everything compare_methods already imports — same instrumentation,
# same backbones, same dataset loader, same judge.
from costrag.backends.embedder import SentenceTransformerEmbedder
from costrag.backends.openai_client import OpenAIClient
from costrag.controller.loop import CostRAGController
from costrag.core.gate import BootstrapReadGate, GateHistory, ScoreGate
from costrag.core.lifecycle import MaterializationScheduler
from costrag.core.trajectory import Trajectory
from costrag.core.types import GateDecision
from costrag.data.eval import bert_f1
from costrag.data.locomo_loader import load_locomo
from costrag.data.memoryagentbench_loader import load_memoryagentbench
from costrag.eval.judge import JUDGE_MODEL, LLMJudge, assert_distinct
from costrag.experiments import _replay_common as common
from costrag.experiments import compare_methods as cm
from costrag.index.memory import MemoryStore
from costrag.instrumentation.stage_tag import query_context
from costrag.instrumentation.token_log import TokenLog


# ---------------------------------------------------------------------------
# 1.  Pluggable SGT  —  a no-op gate that always falls through to the planner
# ---------------------------------------------------------------------------


class NoOpGate(ScoreGate):
    """Gate that always returns ``decisive=False`` — equivalent to the
    un-gated controller (C4/C6). Calibration is preserved so any downstream
    code that inspects thresholds still works.
    """

    def decide(self, c_t, history: GateHistory, thresholds) -> GateDecision:
        return GateDecision(decisive=False, action=None, reason="R5_ambiguous")


# ---------------------------------------------------------------------------
# 2.  Pluggable ADM  —  eager link materialization (A-MEM style)
# ---------------------------------------------------------------------------


def eagerly_materialize_links(
    store: MemoryStore, scheduler: MaterializationScheduler
) -> int:
    """Walk every note and force its link judgment now (the A-MEM eager
    behaviour). Returns the count of materializations performed.

    Notes already materialized are skipped (idempotent).
    """
    n = 0
    # Snapshot the iteration order — ``on_read_depth`` only mutates the
    # note in place, never the store's order, so this is safe.
    for nid in list(store._order):  # noqa: SLF001 — intentional internal access
        note = store.notes[nid]
        if note.links is not None:
            continue
        # Tag stage so cost lands in the right bucket in usage.jsonl. The
        # scheduler itself already wraps in ``stage_tag("link_judge")``;
        # an outer ``__ingest__`` query_context attributes the cost to
        # ingestion (matching A-MEM bookkeeping).
        scheduler.on_read_depth(note, candidate_text_lookup=store.get_text)
        n += 1
    return n


# ---------------------------------------------------------------------------
# 3.  Per-config (gate, scheduler) factory
# ---------------------------------------------------------------------------


_CONFIGS = {
    "c4": dict(gate="off",       links="eager", label="no SGT, no ADM"),
    "c5": dict(gate="full",      links="eager", label="+ SGT only"),
    "c6": dict(gate="off",       links="lazy",  label="+ ADM only"),
    "c7": dict(gate="full",      links="lazy",  label="full CostRAG"),
    "bootstrap": dict(
        gate="bootstrap", links="lazy", label="G1-only bootstrap baseline"
    ),
    "no-links": dict(
        gate="full", links="never", label="never materialize links"
    ),
}


def _make_gate(spec: dict) -> ScoreGate:
    return {
        "off": NoOpGate,
        "bootstrap": BootstrapReadGate,
        "full": ScoreGate,
    }[spec["gate"]]()


def _make_scheduler(spec: dict, llm, k_mat: int = 1) -> MaterializationScheduler:
    return MaterializationScheduler(
        llm=llm,
        enable_links=spec["links"] != "never",
        k_mat=k_mat if spec["links"] == "lazy" else 1,
    )


# ---------------------------------------------------------------------------
# 4.  Per-(config × conversation) unit
# ---------------------------------------------------------------------------


def _ingest_with_adm(spec, conv, embedder, llm, turn_limit, k_mat=1) -> MemoryStore:
    """Ingest one conversation under eager, lazy, or disabled links."""
    store = MemoryStore(embedder=embedder, llm=llm)
    scheduler = _make_scheduler(spec, llm, k_mat)
    turns = conv.turns[:turn_limit] if turn_limit is not None else conv.turns
    n = len(turns)
    for i, turn in enumerate(turns):
        with query_context("__ingest__"):
            store.ingest(
                turn.memory_text(),
                time=float(turn.session_id) + i / max(n, 1),
                note_id=f"{conv.conv_id}_t{i}",
            )
    if spec["links"] == "eager":
        # ``--adm off`` = A-MEM-style eager links: materialize every note's
        # link judgment at ingest, so READ_DEPTH never triggers an LLM
        # call. Stage tag stays "link_judge"; query_context is __ingest__
        # so the cost lands on the write side (A-MEM bookkeeping).
        with query_context("__ingest__"):
            eagerly_materialize_links(store, scheduler)
    return store, scheduler


def _run_one_unit(config: str, conv, args, run_dir: Path, backbone: str):
    spec = _CONFIGS[config]
    conv_id = str(conv.conv_id)
    units_dir = run_dir / "units"
    units_dir.mkdir(parents=True, exist_ok=True)
    results_path = units_dir / f"results-ours-{config}-c{conv_id}.jsonl"
    usage_path = units_dir / f"usage-ours-{config}-c{conv_id}.jsonl"

    # --resume support: a complete unit is skipped and its rows reloaded.
    if args.resume and results_path.exists() and usage_path.exists():
        rows = []
        for ln in results_path.read_text(encoding="utf-8").splitlines():
            ln = ln.strip()
            if not ln:
                continue
            try:
                rows.append(json.loads(ln))
            except json.JSONDecodeError:
                rows = []
                break
        qa_items = conv.qa[: args.qa_limit] if args.qa_limit else conv.qa
        if rows and len(rows) >= len(qa_items):
            print(f"[{config}][conv {conv_id}] resume: skip ({len(rows)} rows)")
            return config, conv_id, rows, results_path, usage_path

    bk = cm._BACKBONES[backbone]
    token_log = TokenLog(usage_path)
    llm = OpenAIClient(
        model=bk["model"],
        token_log=token_log,
        api_model=bk["api_model"],
        base_url=bk["base_url"],
        api_key=os.getenv(bk["key_env"]),
        extra_body=bk.get("extra_body"),
    )
    embedder = SentenceTransformerEmbedder(args.embed_model)

    print(f"[{config}][conv {conv_id}] ingesting ({spec['label']}) ...")
    store, scheduler = _ingest_with_adm(
        spec, conv, embedder, llm, args.turn_limit, args.k_mat
    )
    gate = _make_gate(spec)
    controller = CostRAGController(
        index=store,
        planner_llm=llm,
        generator_llm=llm,
        gate=gate,
        scheduler=scheduler,
        l_max=args.l_max,
        k=args.top_k,
    )

    qa_items = conv.qa[: args.qa_limit] if args.qa_limit else conv.qa
    print(f"[{config}][conv {conv_id}] answering {len(qa_items)} q ...")
    results: list[dict] = []
    with open(results_path, "w", encoding="utf-8") as rf:
        for qa in qa_items:
            errored = False
            try:
                with query_context(qa.qa_id):
                    out = controller.answer(qa.question, qa.qa_id, choices=qa.choices)
                prediction = out["answer"]
                traj: Trajectory = out["trajectory"]
                abstained = traj.abstained
                gate_rule_counts = traj.gate_decision_counts
                n_rounds = traj.n_rounds
                n_planner_calls = traj.n_planner_calls
                error = None
            except Exception as exc:
                prediction, abstained, error = "", False, repr(exc)
                gate_rule_counts, n_rounds, n_planner_calls = {}, 0, 0
                errored = True
                print(f"  [{config}][{qa.qa_id}] ERROR: {exc}")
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
                dataset=args.dataset_name,
                # audit fields — same names as the patched _OursRunner
                gate_rule_counts=gate_rule_counts,
                n_rounds=n_rounds,
                n_planner_calls=n_planner_calls,
                # explicit config tag so merged files are self-describing
                ablation_config=config,
            )
            rf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            rf.flush()
            results.append(rec)
    token_log.close()
    diagnostics = {
        "judge_links_parse_failures": llm.judge_links_parse_failures,
        **scheduler.snapshot_stats(),
    }
    (units_dir / f"diagnostics-ours-{config}-c{conv_id}.json").write_text(
        json.dumps(diagnostics, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"[{config}][conv {conv_id}] done ({len(results)} q).")
    return config, conv_id, results, results_path, usage_path


# ---------------------------------------------------------------------------
# 5.  Per-config merge / judge / report
# ---------------------------------------------------------------------------


def _merge_config(config: str, units, run_dir: Path):
    merged_rp = run_dir / f"results-ours-{config}.jsonl"
    merged_up = run_dir / f"usage-ours-{config}.jsonl"
    rows_all: list[dict] = []
    with open(merged_up, "w", encoding="utf-8") as uf:
        for _cid, rows, _rp, up in units:
            rows_all.extend(rows)
            if up.exists():
                uf.write(up.read_text(encoding="utf-8"))
    return rows_all, merged_rp, merged_up


# ---------------------------------------------------------------------------
# 6.  Main
# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description="CostRAG SGT × ADM ablations")
    ap.add_argument(
        "--backbone",
        default="deepseek-v4-flash",
        choices=sorted(cm._BACKBONES),
        help="generator + planner pricing tier (default: deepseek-v4-flash)",
    )
    ap.add_argument(
        "--configs",
        default="c4,c5,c6,c7",
        help=f"comma-separated subset of: {','.join(_CONFIGS)}",
    )
    ap.add_argument(
        "--dataset-name", choices=("locomo", "memoryagentbench"), default="locomo"
    )
    ap.add_argument(
        "--dataset", default=None,
        help="LoCoMo JSON or MemoryAgentBench parquet directory (default: bundled/local)",
    )
    ap.add_argument(
        "--source-prefixes", default="eventqa_,factconsolidation_",
        help="MemoryAgentBench source prefixes, comma-separated",
    )
    ap.add_argument(
        "--chunk-chars", type=int, default=1800,
        help="MemoryAgentBench context-note size",
    )
    ap.add_argument("--embed-model", default="all-MiniLM-L6-v2")
    ap.add_argument("--limit", type=int, default=None, help="max conversations")
    ap.add_argument(
        "--conv-index", type=str, default=None,
        help="0-based, comma-separated indices to include (default: all 10)",
    )
    ap.add_argument("--turn-limit", type=int, default=None)
    ap.add_argument("--qa-limit", type=int, default=None)
    ap.add_argument("--l-max", type=int, default=3)
    ap.add_argument("--top-k", type=int, default=10)
    ap.add_argument("--k-mat", type=int, default=1,
                    help="materialize lazy links on the k-th depth access")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--stamp", default=None, help="run id (default: new timestamp)")
    ap.add_argument(
        "--resume", action="store_true",
        help="skip (config × conv) units already complete for --stamp",
    )
    ap.add_argument("--judge-workers", type=int, default=6)
    ap.add_argument(
        "--predict-only", action="store_true",
        help="skip judge + report; only run the answer phase",
    )
    ap.add_argument("--out", default="runs/compare")
    args = ap.parse_args()

    configs: Sequence[str] = [c.strip() for c in args.configs.split(",") if c.strip()]
    for c in configs:
        if c not in _CONFIGS:
            raise SystemExit(f"unknown config {c!r}; choose from {list(_CONFIGS)}")

    common.load_env()
    bk = cm._BACKBONES[args.backbone]
    if not os.getenv(bk["key_env"]):
        raise SystemExit(f"backbone {args.backbone!r} needs ${bk['key_env']}")
    assert_distinct(JUDGE_MODEL, bk["model"])

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    stamp = args.stamp or (time.strftime("%Y%m%d-%H%M%S") + "-ablation")
    run_dir = out_dir / stamp
    run_dir.mkdir(parents=True, exist_ok=True)

    if args.dataset_name == "memoryagentbench":
        source_prefixes = tuple(
            value.strip() for value in args.source_prefixes.split(",") if value.strip()
        )
        conversations = load_memoryagentbench(
            args.dataset,
            source_prefixes=source_prefixes,
            chunk_chars=args.chunk_chars,
        )
    else:
        conversations = load_locomo(args.dataset)
    if args.conv_index is not None:
        picked = [int(i) for i in args.conv_index.split(",") if i.strip() != ""]
        conversations = [conversations[i] for i in picked]
    if args.limit is not None:
        conversations = conversations[: args.limit]
    if not conversations:
        raise SystemExit("no histories matched the dataset filters")

    total_qa = sum(
        len(c.qa[: args.qa_limit] if args.qa_limit else c.qa) for c in conversations
    )
    print(
        f"backbone={args.backbone}  stamp={stamp}\n"
        f"dataset={args.dataset_name}  "
        f"{len(configs)} configs × {len(conversations)} histories = "
        f"{len(configs) * len(conversations)} units, {total_qa} QA / config"
    )

    bert_f1("warm", ["up"])

    units_in: list[tuple[str, object]] = [(c, conv) for c in configs for conv in conversations]
    workers = args.workers if args.workers > 0 else min(len(units_in), 10)

    unit_results: dict[tuple[str, str], tuple] = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(_run_one_unit, c, conv, args, run_dir, args.backbone):
                (c, str(conv.conv_id))
            for c, conv in units_in
        }
        for fut in as_completed(futures):
            cid_key = futures[fut]
            try:
                config, conv_id, rows, rp, up = fut.result()
                unit_results[(config, conv_id)] = (conv_id, rows, rp, up)
            except Exception as exc:
                print(f"[{cid_key}] FAILED: {exc!r}")

    if args.predict_only:
        print(f"\npredict-only: stamp={stamp}; judge later with the same stamp.")
        return

    judge_log = TokenLog(run_dir / "usage-judge.jsonl")
    judge_llm = OpenAIClient(
        model=JUDGE_MODEL,
        token_log=judge_log,
        api_key=os.getenv("OPENAI_API_KEY"),
        default_temperature=0.0,
    )
    judge = LLMJudge(judge_llm, out_dir / "judge_cache.jsonl")

    # Per-config merge, judge, write summary.
    for config in configs:
        units = [
            unit_results[(config, str(c.conv_id))]
            for c in conversations
            if (config, str(c.conv_id)) in unit_results
        ]
        if not units:
            print(f"[{config}] no units completed — skipped")
            continue
        results, merged_rp, merged_up = _merge_config(config, units, run_dir)
        common.judge_results(results, judge, workers=args.judge_workers)
        with open(merged_rp, "w", encoding="utf-8") as rf:
            for r in results:
                rf.write(json.dumps(r, ensure_ascii=False) + "\n")
        # Quick per-config rollup printed to stdout (Table 4 row values).
        n = len(results)
        f1 = sum(r["token_f1"] for r in results) / n
        cost, _llm_sec = common.run_cost(merged_up)
        ja = sum(1 for r in results if r.get("judge_correct")) / n
        gate = _CONFIGS[config]["gate"]
        links = _CONFIGS[config]["links"]
        print(
            f"[{config}] {_CONFIGS[config]['label']:25s}  "
            f"gate={gate:9s} links={links:5s}  "
            f"JAcc={ja:.4f}  F1={f1:.4f}  Cost=${cost:.4f}"
        )


if __name__ == "__main__":
    main()
