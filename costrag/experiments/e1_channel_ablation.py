"""E1: Channel ablation.

The critical first experiment. Determines whether the answerability
channel survives in CostRAG.

Configurations (per dataset × backbone):

* ``sem``        — semantic only (= RAPTOR baseline)
* ``sem+kw``     — proposed 2-channel min-fusion
* ``sem+ans+kw`` — current paper's 3-channel
* ``sem+ans``    — sanity check (no keyword)

For each, build the tree (with appropriate channels), run the existing
query set, record both quality (F1/ROUGE-1) and cost (build $, per-
query $).

Decision rule (DESIGN.md §7.2):

* If ``sem+kw`` is within 1pt of ``sem+ans+kw`` on ≥ 2/3 datasets →
  drop answerability channel; subsequent experiments use 2-channel.
* If ``sem+ans+kw`` significantly exceeds ``sem+kw`` on ≥ 2/3 → keep
  answerability with ADM cost amortization.

Run::

    python -m costrag.experiments.e1_channel_ablation \\
        --dataset narrativeqa --backbone deepseek-v3-2 --channels sem+kw
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from costrag.backends.base import MockLLMClient
from costrag.instrumentation.token_log import TokenLog


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_channels(arg: str) -> set[str]:
    valid_channels = {"sem", "kw", "ans"}
    pieces = {p.strip() for p in arg.split("+")}
    unknown = pieces - valid_channels
    if unknown:
        raise ValueError(f"Unknown channels: {unknown}")
    if "sem" not in pieces:
        raise ValueError("Channel set must include 'sem'")
    return pieces


def main() -> None:
    parser = argparse.ArgumentParser(description="E1: Channel ablation")
    parser.add_argument("--dataset", required=True,
                        choices=["narrativeqa", "qasper", "quality"])
    parser.add_argument("--backbone", required=True,
                        help="e.g. deepseek-v3-2, claude-sonnet-4-6")
    parser.add_argument("--channels", required=True,
                        help="e.g. sem, sem+kw, sem+ans+kw, sem+ans")
    parser.add_argument("--out", default="runs/e1/",
                        help="Output directory for logs and results")
    parser.add_argument("--n-queries", type=int, default=None,
                        help="Optional: limit number of queries for smoke runs")
    args = parser.parse_args()

    channels = _parse_channels(args.channels)
    print(f"[E1] Running channel ablation:")
    print(f"     dataset    = {args.dataset}")
    print(f"     backbone   = {args.backbone}")
    print(f"     channels   = {sorted(channels)}")
    print(f"     out_dir    = {args.out}")

    run_id = f"e1_{args.dataset}_{args.backbone}_{''.join(sorted(channels))}"
    out_dir = Path(args.out) / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "usage.jsonl"
    token_log = TokenLog(log_path)

    # NOTE: This is the scaffolding only. The actual pipeline (load
    # dataset, build TreeIndex with the requested channels, run queries,
    # score) is implemented in Week 2 once the index modules are filled
    # in. For now we emit a placeholder so the file is runnable.
    _placeholder_run(token_log, run_id, channels)

    token_log.close()
    print(f"[E1] Wrote token log: {log_path}")


def _placeholder_run(log: TokenLog, run_id: str, channels: set[str]) -> None:
    """Minimal placeholder so this script is executable end-to-end.

    Emits a single mock CallRecord per "query" to verify the logging
    plumbing works. Will be replaced with the real pipeline in Week 2.
    """
    from costrag.instrumentation.stage_tag import query_context, stage_tag

    llm = MockLLMClient(token_log=log)
    for i in range(3):
        with query_context(f"{run_id}_q{i}"):
            with stage_tag("retrieval_bootstrap"):
                pass  # no LLM call in retrieval
            with stage_tag("planner"):
                llm.call("choose action: ...")
            with stage_tag("generator"):
                llm.call("answer: ...")


if __name__ == "__main__":
    main()
