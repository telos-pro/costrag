"""LoCoMo replay scaffold — Week 4/5 implementation.

End-to-end loop for LoCoMo:

1. Build empty ``MemoryStore``.
2. Ingest all conversation turns (no LLM calls under ADM).
3. For each of 150 balanced queries, run controller and score.
4. Emit per-query results + JSONL token log.

The ingest phase intentionally produces ZERO LLM calls under ADM
(``enable_links=True``, ``enable_questions=True`` but no triggers yet).
This is the experiment that proves write-side savings.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay LoCoMo with given config")
    parser.add_argument("--config", required=True,
                        help="YAML config (e.g. configs/c7_full.yaml)")
    parser.add_argument("--backbone", required=True)
    parser.add_argument("--out", default="runs/locomo/")
    parser.add_argument("--n-queries", type=int, default=150)
    args = parser.parse_args()

    print(f"[LoCoMo] config={args.config} backbone={args.backbone} n={args.n_queries}")
    raise NotImplementedError(
        "LoCoMo replay — Week 4/5; depends on Week 2 MemoryStore + Week 4 controller."
    )


if __name__ == "__main__":
    main()
