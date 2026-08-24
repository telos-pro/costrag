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
* **``--backbone``** — pricing-tier choice: ``gpt-4o-mini``, ``deepseek``
  (V3.2), ``deepseek-v4-flash``, ``deepseek-v4-pro``.
* **LLM-judge accuracy** — the pre-registered primary metric (``EVAL.md`` §5),
  with a fixed ``gpt-5`` judge, cached on disk; token-F1 stays as secondary.
* **``--resume``** — skip (method, conversation) units already completed for
  the given ``--stamp``.
* **``--judge-only``** — skip answering; judge + report an already-answered
  run (by ``--stamp``). Decouples the slow, rate-limited judge phase from
  answering; resumable via the on-disk verdict cache.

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

# Pricing tiers. DeepSeek is OpenAI-compatible, so the same OpenAIClient
# drives it via base_url + api_model (DESIGN §7.3). The DeepSeek V4 models
# expose their model id directly (deepseek-chat/-reasoner are deprecated,
# retired 2026-07-24) and default to Thinking mode — we force Non-Thinking
# via extra_body so token counts / $ reflect the non-reasoning regime.
_DEEPSEEK_BASE_URL = "https://api.deepseek.com"
_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
_V4_NON_THINKING = {"thinking": {"type": "disabled"}}
_BACKBONES: dict[str, dict] = {
    "gpt-5.6-sol": {
        "model": "gpt-5.6-sol",
        "api_model": "gpt-5.6-sol",
        "base_url": None,
        "key_env": "OPENAI_API_KEY",
        "extra_body": None,
        "reasoning_effort": "none",
    },
    "gpt-5.6-luna": {
        "model": "gpt-5.6-luna",
        "api_model": "gpt-5.6-luna",
        "base_url": None,
        "key_env": "OPENAI_API_KEY",
        "extra_body": None,
        "reasoning_effort": "none",
    },
    "gpt-4o-mini": {
        "model": "gpt-4o-mini",
        "api_model": "gpt-4o-mini",
        "base_url": None,
        "key_env": "OPENAI_API_KEY",
        "extra_body": None,
    },
    "gpt-4o": {
        "model": "gpt-4o",
        "api_model": "gpt-4o",
        "base_url": None,
        "key_env": "OPENAI_API_KEY",
        "extra_body": None,
    },
    "deepseek": {
        "model": "deepseek-v3-2",
        "api_model": "deepseek-chat",
        "base_url": _DEEPSEEK_BASE_URL,
        "key_env": "DEEPSEEK_API_KEY",
        "extra_body": None,
    },
    "deepseek-v4-flash": {
        "model": "deepseek-v4-flash",
        "api_model": "deepseek-v4-flash",
        "base_url": _DEEPSEEK_BASE_URL,
        "key_env": "DEEPSEEK_API_KEY",
        "extra_body": _V4_NON_THINKING,
    },
    "deepseek-v4-pro": {
        "model": "deepseek-v4-pro",
        "api_model": "deepseek-v4-pro",
        "base_url": _DEEPSEEK_BASE_URL,
        "key_env": "DEEPSEEK_API_KEY",
        "extra_body": _V4_NON_THINKING,
    },
    "hy3-preview": {
        "model": "tencent-hy3-preview",
        "api_model": "tencent/hy3-preview",
        "base_url": _OPENROUTER_BASE_URL,
        "key_env": "OPENROUTER_API_KEY",
        "extra_body": None,
    },
    "gemini-3-1-pro-preview": {
        "model": "gemini-3-1-pro",
        "api_model": "google/gemini-3.1-pro-preview",
        "base_url": _OPENROUTER_BASE_URL,
        "key_env": "OPENROUTER_API_KEY",
        "extra_body": None,
    },
    "kimi-k2-6": {
        "model": "moonshot-kimi-k2-6",
        "api_model": "moonshotai/kimi-k2.6",
        "base_url": _OPENROUTER_BASE_URL,
        "key_env": "OPENROUTER_API_KEY",
        "extra_body": None,
    },
}


class _OursRunner:
    """Thin uniform wrapper over ``CostRAGController`` so the driver loop can
    treat all methods identically (``.answer(question, qa_id)``)."""

    def __init__(self, controller: CostRAGController) -> None:
        self.controller = controller

    def answer(self, question: str, qa_id: str, choices: list[str] | None = None) -> dict:
        out = self.controller.answer(question, qa_id, choices=choices)
        traj = out["trajectory"]
        return {
            "answer": out["answer"],
            "abstained": traj.abstained,
            # SGT rule firing audit — needed to rebuild tab:gate-dist from
            # results-*.jsonl without re-running. Cheap to log.
            "gate_rule_counts": traj.gate_decision_counts,
            "n_rounds": traj.n_rounds,
            "n_planner_calls": traj.n_planner_calls,
        }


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
            scheduler=MaterializationScheduler(llm=llm, k_mat=args.k_mat),
            l_max=args.l_max,
            k=args.top_k,
        )
        return _OursRunner(controller)
    raise ValueError(f"unknown method: {method!r}")


def _qa_items(conv, args) -> list:
    return conv.qa[: args.qa_limit] if args.qa_limit is not None else conv.qa


def _run_dir(out_dir: Path, stamp: str) -> Path:
    """Directory holding one run's artefacts: ``<out>/<stamp>/``.

    Every run is self-contained in its own folder so runs never mix; the
    only shared file is ``<out>/judge_cache.jsonl`` (a cross-run cache).
    """
    return out_dir / stamp


def _merged_paths(out_dir: Path, method: str, stamp: str) -> tuple[Path, Path]:
    """Merged per-method ``(results, usage)`` paths for a run."""
    d = _run_dir(out_dir, stamp)
    return d / f"results-{method}.jsonl", d / f"usage-{method}.jsonl"


def _unit_paths(out_dir: Path, method: str, conv_id: str, stamp: str):
    """Per-(method, conversation) unit ``(results, usage)`` paths.

    Unit files live in a ``units/`` subdir of the run directory, so the run
    folder's top level holds only the merged artefacts.
    """
    d = _run_dir(out_dir, stamp) / "units"
    return (
        d / f"results-{method}-c{conv_id}.jsonl",
        d / f"usage-{method}-c{conv_id}.jsonl",
    )


def _run_one_unit(method, conv, args, out_dir, stamp, backbone):
    """Run one (method, conversation) unit. Returns (method, conv_id, results,
    results_path, usage_path).

    Self-contained and thread-safe: own ``TokenLog``, ``OpenAIClient`` and
    scoring ``Embedder``; stage tags / query ids are thread-local.
    """
    conv_id = str(conv.conv_id)
    results_path, usage_path = _unit_paths(out_dir, method, conv_id, stamp)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    qa_items = _qa_items(conv, args)

    # --resume: a unit whose result file is complete is skipped and reloaded.
    if args.resume and results_path.exists() and usage_path.exists():
        rows = []
        corrupt = False
        for ln in results_path.read_text(encoding="utf-8").splitlines():
            ln = ln.strip()
            if not ln:
                continue
            try:
                rows.append(json.loads(ln))
            except json.JSONDecodeError:
                corrupt = True
        if corrupt:
            print(
                f"[{method}][conv {conv_id}] resume: corrupt results file "
                f"({len(rows)} valid rows) — re-running unit"
            )
        elif len(rows) >= len(qa_items):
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
        extra_body=bk.get("extra_body"),
        default_reasoning_effort=bk.get("reasoning_effort"),
    )
    embedder = SentenceTransformerEmbedder(args.embed_model)

    results: list[dict] = []
    print(f"[{method}][conv {conv_id}] ingesting ...")
    runner = _build_runner(method, conv, llm, embedder, args)
    print(f"[{method}][conv {conv_id}] answering {len(qa_items)} q ...")
    with open(results_path, "w", encoding="utf-8") as rf:
        for qa in qa_items:
            errored = False
            # LoCoMo category 5 (adversarial): the loader attaches the
            # 2-choice options (gold = adversarial_answer, distractor =
            # "Not mentioned ..."); other categories carry choices=None.
            choices = qa.choices
            try:
                with query_context(qa.qa_id):
                    out = runner.answer(qa.question, qa.qa_id, choices=choices)
                prediction = out["answer"]
                abstained = out.get("abstained", False)
                error = None
            except Exception as exc:  # keep the run alive on transient errors
                prediction, abstained, error = "", False, repr(exc)
                errored = True
                out = {}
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
            # Pass through any optional method-specific audit fields (e.g.
            # CostRAG's SGT rule firing histogram). Only present on ``ours``.
            for k in ("gate_rule_counts", "n_rounds", "n_planner_calls"):
                if k in out:
                    rec[k] = out[k]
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
    merged_rp, merged_up = _merged_paths(out_dir, method, stamp)
    merged_rp.parent.mkdir(parents=True, exist_ok=True)
    with open(merged_up, "w", encoding="utf-8") as uf:
        for _cid, _rows, _rp, up in units:
            if up.exists():
                uf.write(up.read_text(encoding="utf-8"))
    return merged_results, merged_rp, merged_up


def _load_units_from_disk(methods, conversations, out_dir, stamp):
    """Reconstruct ``unit_results`` from per-unit result files already on disk.

    Used by ``--judge-only``: the answering phase is skipped entirely and the
    judge / report phase runs against a previously-answered run (identified
    by ``--stamp``).
    """
    unit_results: dict[tuple[str, str], tuple] = {}
    for method in methods:
        for conv in conversations:
            conv_id = str(conv.conv_id)
            results_path, usage_path = _unit_paths(out_dir, method, conv_id, stamp)
            if not results_path.exists():
                continue
            rows = [
                json.loads(ln)
                for ln in results_path.read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            if rows:
                unit_results[(method, conv_id)] = (
                    conv_id,
                    rows,
                    results_path,
                    usage_path,
                )
    return unit_results


def _latest_stamp(out_dir: Path, backbone_model: str) -> str | None:
    """Most recent run stamp under ``out_dir`` whose backbone matches.

    Each run is a ``<out>/<stamp>/`` directory; the backbone is identified
    from the ``model`` field of one merged method usage log inside it. Lets
    ``--resume`` / ``--judge-only`` continue the previous run of the same
    backbone without the caller copying a ``--stamp`` by hand.
    """
    candidates: list[tuple[float, str]] = []
    if not out_dir.is_dir():
        return None
    for d in out_dir.iterdir():
        if not d.is_dir():
            continue
        usage = sorted(
            u for u in d.glob("usage-*.jsonl") if not u.name.startswith("usage-judge")
        )
        if not usage:
            continue
        try:
            first = usage[0].open(encoding="utf-8").readline().strip()
        except OSError:
            continue
        if not first:
            continue
        try:
            if json.loads(first).get("model") == backbone_model:
                candidates.append((d.stat().st_mtime, d.name))
        except json.JSONDecodeError:
            pass
    return max(candidates)[1] if candidates else None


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
    ap.add_argument("--k-mat", type=int, default=1,
                    help="materialize lazy links on the k-th depth access (ours)")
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
    ap.add_argument(
        "--stamp",
        default=None,
        help="run id (default: new timestamp). With --resume/--judge-only and "
        "no --stamp, the most recent run of this backbone is auto-detected.",
    )
    ap.add_argument(
        "--resume",
        action="store_true",
        help="skip (method, conversation) units already complete for --stamp",
    )
    ap.add_argument("--judge-workers", type=int, default=6, help="parallel judge calls")
    ap.add_argument(
        "--judge-only",
        action="store_true",
        help="skip answering; only judge + report an already-answered run. "
        "Auto-detects the latest stamp for the backbone (or pass --stamp). "
        "Resumable: re-run to fill verdicts left un-judged.",
    )
    ap.add_argument(
        "--predict-only",
        action="store_true",
        help="answer only; skip the judge + report phase. Pair with a later "
        "--judge-only run for fully decoupled answering / judging.",
    )
    ap.add_argument("--out", default="runs/compare")
    args = ap.parse_args()

    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    for m in methods:
        if m not in _METHODS:
            raise SystemExit(f"unknown method {m!r}; choose from {_METHODS}")

    common.load_env()
    bk = _BACKBONES[args.backbone]
    # The answering phase needs the backbone key; --judge-only does not
    # (it only calls the judge, which uses OPENAI_API_KEY).
    if not args.judge_only and not os.getenv(bk["key_env"]):
        raise SystemExit(
            f"backbone {args.backbone!r} needs ${bk['key_env']} — add it to .env"
        )
    # Anti-self-preference: the judge must not be the system's generator.
    assert_distinct(JUDGE_MODEL, bk["model"])

    if args.judge_only and args.predict_only:
        raise SystemExit("--judge-only and --predict-only are mutually exclusive")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Stamp resolution: explicit --stamp wins; otherwise --resume/--judge-only
    # auto-continue this backbone's most recent run; a plain run gets a new id.
    if args.stamp:
        stamp = args.stamp
    elif args.resume or args.judge_only:
        stamp = _latest_stamp(out_dir, bk["model"])
        if stamp is None:
            mode = "--judge-only" if args.judge_only else "--resume"
            raise SystemExit(
                f"{mode}: no previous {args.backbone!r} run found in {out_dir} — "
                f"start a fresh run, or pass --stamp explicitly"
            )
        print(f"auto-resume: continuing most recent {args.backbone} run → stamp {stamp}")
    else:
        stamp = time.strftime("%Y%m%d-%H%M%S")

    # Each run is self-contained in <out>/<stamp>/ so runs never mix.
    run_directory = _run_dir(out_dir, stamp)
    run_directory.mkdir(parents=True, exist_ok=True)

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

    unit_results: dict[tuple[str, str], tuple] = {}
    if args.judge_only:
        # Skip answering entirely; load the already-answered run from disk.
        unit_results = _load_units_from_disk(methods, conversations, out_dir, stamp)
        if not unit_results:
            raise SystemExit(
                f"--judge-only: no result files for stamp {stamp!r} in {out_dir}"
            )
        rows_n = sum(len(v[1]) for v in unit_results.values())
        print(
            f"judge-only: loaded {len(unit_results)} units / {rows_n} answered "
            f"rows from disk — skipping the answering phase"
        )
    else:
        # Pre-warm the BERTScore model once, single-threaded (lazy
        # process-global scorer would otherwise race across worker threads).
        bert_f1("warm", ["up"])

        # All (method, conversation) units are independent — each builds a
        # fresh runner and its own instrumentation. Run them concurrently.
        units = [(m, conv) for m in methods for conv in conversations]
        workers = args.workers if args.workers > 0 else min(len(units), 16)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(
                    _run_one_unit, m, conv, args, out_dir, stamp, args.backbone
                ): (m, str(conv.conv_id))
                for m, conv in units
            }
            for fut in as_completed(futures):
                m, cid = futures[fut]
                try:
                    method, conv_id, rows, rp, up = fut.result()
                    unit_results[(method, conv_id)] = (conv_id, rows, rp, up)
                except Exception as exc:  # one unit failing must not sink the rest
                    print(f"[{m}][conv {cid}] FAILED: {exc!r}")

    if args.predict_only:
        done = sum(len(v[1]) for v in unit_results.values())
        print(
            f"\npredict-only: answered {len(unit_results)} units / {done} rows "
            f"(stamp {stamp}). Judge later with:\n"
            f"  --backbone {args.backbone} --stamp {stamp} --judge-only"
        )
        return

    # Build the cached LLM judge (its own TokenLog so judge $ stays off every
    # system's cost). The judge cache is shared across runs, so it lives at
    # the <out> top level, not inside the per-run folder.
    judge_log = TokenLog(run_directory / "usage-judge.jsonl")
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
    summary_dest = (run_directory / "summary_table.md") if is_smoke else None
    compact_dest = (run_directory / "summary_compact.md") if is_smoke else None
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
