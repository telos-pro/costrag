"""Long-document evaluation runner — NarrativeQA / QuALITY.

The long-document counterpart of ``compare_methods.py`` (which covers the
long-conversation / LoCoMo scenario). For each document it builds a RAPTOR
``TreeIndex`` and runs the full CostRAG controller (SGT) over the document's
QA bank, then scores and reports.

Scenario specifics (DESIGN §7.3, EVAL.md §4):

* **NarrativeQA** — open-ended QA; primary metric ROUGE-L, secondary token-F1.
* **QuALITY** — 4-choice multiple-choice; primary metric accuracy.
* The memory baselines (A-MEM / MemGPT / MemoryBank) and ADM do **not** apply
  to long documents; only CostRAG-with-SGT is run here.

The expensive RAPTOR tree build (clustering + per-cluster summarization) is
cached to disk per ``(dataset, doc_id, backbone, embed-model)`` — a re-run
with ``--resume`` (or simply the same cache dir) skips the build.

Cheap smoke (a few cents)::

    python -m costrag.experiments.longdoc_eval \\
        --dataset quality --backbone deepseek --limit 3 --qa-limit 5
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
import traceback
from pathlib import Path

from costrag.backends.embedder import SentenceTransformerEmbedder
from costrag.backends.openai_client import OpenAIClient
from costrag.controller.loop import CostRAGController
from costrag.core.gate import ScoreGate
from costrag.core.lifecycle import MaterializationScheduler
from costrag.data.narrativeqa_loader import load_narrativeqa
from costrag.data.quality_loader import load_quality
from costrag.eval.mcq import quality_accuracy
from costrag.experiments import _replay_common as common
from costrag.index.tree import TreeIndex
from costrag.instrumentation.stage_tag import query_context
from costrag.instrumentation.token_log import TokenLog

# Pricing tiers (subset of compare_methods._BACKBONES — long-document runs
# never need the memory baselines, so this file keeps its own small copy).
_DEEPSEEK_BASE_URL = "https://api.deepseek.com"
_V4_NON_THINKING = {"thinking": {"type": "disabled"}}
_BACKBONES: dict[str, dict] = {
    "gpt-4o-mini": {
        "model": "gpt-4o-mini", "api_model": "gpt-4o-mini",
        "base_url": None, "key_env": "OPENAI_API_KEY", "extra_body": None,
    },
    "gpt-4o": {
        "model": "gpt-4o", "api_model": "gpt-4o",
        "base_url": None, "key_env": "OPENAI_API_KEY", "extra_body": None,
    },
    "deepseek": {
        "model": "deepseek-v3-2", "api_model": "deepseek-chat",
        "base_url": _DEEPSEEK_BASE_URL, "key_env": "DEEPSEEK_API_KEY",
        "extra_body": None,
    },
    "deepseek-v4-flash": {
        "model": "deepseek-v4-flash", "api_model": "deepseek-v4-flash",
        "base_url": _DEEPSEEK_BASE_URL, "key_env": "DEEPSEEK_API_KEY",
        "extra_body": _V4_NON_THINKING,
    },
    "deepseek-v4-pro": {
        "model": "deepseek-v4-pro", "api_model": "deepseek-v4-pro",
        "base_url": _DEEPSEEK_BASE_URL, "key_env": "DEEPSEEK_API_KEY",
        "extra_body": _V4_NON_THINKING,
    },
}

_LOADERS = {"narrativeqa": load_narrativeqa, "quality": load_quality}

_SUMMARY_COLUMNS = [
    "Timestamp", "Backbone", "Dataset", "Model", "L_max",
    "Docs", "Queries", "Scored", "Abstain", "Error",
    "ROUGE-L", "Token-F1", "EM", "ROUGE-2", "Accuracy",
    "Cost $", "$/Query", "LLM Latency/Q (s)", "Results",
]


def _tree_cache_path(out_dir: Path, dataset: str, doc_id: str,
                     backbone: str, embed_model: str) -> Path:
    """On-disk cache path for one document's built RAPTOR tree.

    Keyed by everything that changes the flattened tree: the dataset, the
    document, the summarization backbone, and the node encoder.
    """
    safe_doc = "".join(c if c.isalnum() else "_" for c in str(doc_id))[:64]
    safe_embed = "".join(c if c.isalnum() else "_" for c in embed_model)
    return (out_dir / "_treecache" / dataset
            / f"{safe_doc}-{backbone}-{safe_embed}.pkl")


def _get_tree(doc, embedder, llm, cache_path: Path) -> TreeIndex:
    """Build (or load from cache) the RAPTOR ``TreeIndex`` for one document."""
    if cache_path.exists():
        print(f"  tree: cache hit ({cache_path.name})")
        return TreeIndex.load(str(cache_path), embedder, llm)
    print(f"  tree: building RAPTOR tree ({len(doc.text)} chars) ...")
    index = TreeIndex(embedder=embedder, llm=llm)
    with query_context(f"__build__{doc.doc_id}"):
        index.build(doc.text)
    index.save(str(cache_path))
    print(f"  tree: built {len(index)} nodes, cached → {cache_path.name}")
    return index


def _score(prediction: str, qa, embedder, dataset: str) -> dict:
    """Per-question metrics: the six deterministic metrics, plus QuALITY
    accuracy on the multiple-choice dataset."""
    rec = common.score_prediction(prediction, qa, embedder)
    if dataset == "quality" and qa.choices:
        rec["accuracy"] = quality_accuracy(prediction, qa.answer, qa.choices)
    return rec


def _run_document(doc, embedder, llm, args, out_dir, results_file) -> list[dict]:
    """Build the tree, answer every QA item for one document, write rows."""
    cache_path = _tree_cache_path(
        out_dir, args.dataset, doc.doc_id, args.backbone, args.embed_model
    )
    index = _get_tree(doc, embedder, llm, cache_path)
    controller = CostRAGController(
        index=index,
        planner_llm=llm,
        generator_llm=llm,
        gate=ScoreGate(),
        scheduler=MaterializationScheduler(llm=llm),  # inert on trees
        l_max=args.l_max,
    )
    qa_items = doc.qa[: args.qa_limit] if args.qa_limit is not None else doc.qa
    rows: list[dict] = []
    print(f"  answering {len(qa_items)} questions ...")
    for qa in qa_items:
        errored = False
        try:
            with query_context(qa.qa_id):
                out = controller.answer(qa.question, qa.qa_id, choices=qa.choices)
            prediction = out["answer"]
            abstained = bool(out["trajectory"].abstained)
            error = None
        except Exception as exc:  # keep the run alive on transient errors
            prediction, abstained, error = "", False, repr(exc)
            errored = True
            print(f"    [{qa.qa_id}] ERROR: {exc}")
            traceback.print_exc()
        rec = _score(prediction, qa, embedder, args.dataset)
        rec.update(
            qa_id=qa.qa_id,
            doc_id=doc.doc_id,
            dataset=args.dataset,
            question=qa.question,
            gold=qa.answer,
            references=qa.references,
            choices=qa.choices,
            prediction=prediction,
            abstained=abstained,
            errored=errored,
            error=error,
        )
        results_file.write(json.dumps(rec, ensure_ascii=False) + "\n")
        results_file.flush()
        rows.append(rec)
    return rows


def _report(results: list[dict], args, results_path: Path, usage_path: Path,
            model: str, stamp: str) -> None:
    """Print a console summary and append one row to runs/longdoc_summary.md."""
    scored = [r for r in results if not r.get("errored")]
    errored = [r for r in results if r.get("errored")]
    abstained = sum(1 for r in scored if r.get("abstained"))
    n = len(results)

    def m(key: str) -> float | None:
        return common.mean([r.get(key) for r in scored])

    total_cost, total_llm_s = common.run_cost(usage_path)

    print(f"\n=== CostRAG — {args.dataset} ({args.backbone}) ===")
    print(f"documents: {len({r['doc_id'] for r in results})}")
    print(f"queries:   {n}  (scored {len(scored)}, errored {len(errored)}, "
          f"abstained {abstained})")
    primary = "rouge_l" if args.dataset == "narrativeqa" else "accuracy"
    print(f"PRIMARY  {primary}: {common.fmt(m(primary))}")
    for key, label in (("token_f1", "token-F1"), ("exact_match", "exact-match"),
                        ("rouge_2", "ROUGE-2 "), ("rouge_l", "ROUGE-L ")):
        print(f"  {label}: {common.fmt(m(key))}")
    if n:
        print(f"cost: ${total_cost:.4f} (${total_cost / n:.4f}/q)  "
              f"LLM latency: {total_llm_s / n:.2f}s/q")
    print(f"results:   {results_path}")
    print(f"token log: {usage_path}")

    row = [
        stamp, args.backbone, args.dataset, model, str(args.l_max),
        str(len({r["doc_id"] for r in results})), str(n), str(len(scored)),
        str(abstained), str(len(errored)),
        common.fmt(m("rouge_l")), common.fmt(m("token_f1")),
        common.fmt(m("exact_match")), common.fmt(m("rouge_2")),
        common.fmt(m("accuracy")) if args.dataset == "quality" else "-",
        f"${total_cost:.4f}",
        f"${total_cost / n:.4f}" if n else "$0",
        f"{total_llm_s / n:.2f}" if n else "0",
        results_path.name,
    ]
    table_path = common._REPO_ROOT / "runs" / "longdoc_summary.md"
    common._write_table(table_path, _SUMMARY_COLUMNS, row)
    print(f"summary:   {table_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Long-document QA runner (CostRAG)")
    ap.add_argument("--dataset", required=True, choices=sorted(_LOADERS))
    ap.add_argument("--backbone", default="deepseek", choices=sorted(_BACKBONES),
                    help="generator/planner/summary pricing tier")
    ap.add_argument("--split", default=None,
                    help="HF split (loader default: narrativeqa=test, "
                         "quality=validation)")
    ap.add_argument("--embed-model", default="all-MiniLM-L6-v2",
                    help="local node/query encoder (free)")
    ap.add_argument("--limit", type=int, default=None, help="max documents")
    ap.add_argument("--qa-limit", type=int, default=None,
                    help="max QA per document")
    ap.add_argument("--l-max", type=int, default=3,
                    help="controller loop budget")
    ap.add_argument("--stamp", default=None, help="run id (default: timestamp)")
    ap.add_argument("--resume", action="store_true",
                    help="skip documents already fully answered for --stamp")
    ap.add_argument("--out", default="runs/longdoc")
    args = ap.parse_args()

    common.load_env()
    bk = _BACKBONES[args.backbone]
    if not os.getenv(bk["key_env"]):
        raise SystemExit(
            f"backbone {args.backbone!r} needs ${bk['key_env']} — add it to .env"
        )

    out_dir = Path(args.out)
    stamp = args.stamp or time.strftime("%Y%m%d-%H%M%S")
    run_dir = out_dir / stamp
    run_dir.mkdir(parents=True, exist_ok=True)
    results_path = run_dir / f"results-{args.dataset}.jsonl"
    usage_path = run_dir / f"usage-{args.dataset}.jsonl"

    # --resume: reload an already-complete result file and skip those docs.
    done_docs: set[str] = set()
    existing_rows: list[dict] = []
    if args.resume and results_path.exists():
        existing_rows = [
            json.loads(ln)
            for ln in results_path.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        done_docs = {r["doc_id"] for r in existing_rows}
        print(f"resume: {len(existing_rows)} rows / {len(done_docs)} docs on disk")

    load_kwargs = {"limit": args.limit}
    if args.split is not None:
        load_kwargs["split"] = args.split
    print(f"loading {args.dataset} ...")
    documents = _LOADERS[args.dataset](**load_kwargs)
    print(f"backbone={args.backbone} ({bk['model']})  stamp={stamp}\n"
          f"{len(documents)} documents")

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

    all_rows: list[dict] = list(existing_rows)
    # Append mode so a --resume run keeps prior rows; "w" for a fresh run.
    mode = "a" if (args.resume and results_path.exists()) else "w"
    with open(results_path, mode, encoding="utf-8") as rf:
        for i, doc in enumerate(documents):
            if doc.doc_id in done_docs:
                print(f"[{i + 1}/{len(documents)}] doc {doc.doc_id}: resume skip")
                continue
            print(f"[{i + 1}/{len(documents)}] doc {doc.doc_id} "
                  f"({len(doc.qa)} QA)")
            try:
                rows = _run_document(doc, embedder, llm, args, out_dir, rf)
                all_rows.extend(rows)
            except Exception as exc:  # one document must not sink the run
                print(f"  doc {doc.doc_id} FAILED: {exc!r}")
                traceback.print_exc()

    token_log.close()
    if not all_rows:
        print("no results produced")
        return
    _report(all_rows, args, results_path, usage_path, bk["model"], stamp)


if __name__ == "__main__":
    main()
