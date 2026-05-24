"""Re-score category-5 (adversarial) rows of a finished run after the
``locomo_loader`` cat-5 gold fix.

Background: an earlier ``locomo_loader`` bug set the cat-5 gold to the
distractor string ``"Not mentioned in the conversation"`` instead of the
dataset's ``adversarial_answer``. The A-MEM reference (``load_dataset.py``:
``QA.final_answer`` returns ``adversarial_answer`` for category 5) and
``costrag.eval.cat5`` are unambiguous — the gold is ``adversarial_answer``.

The bug only affected **scoring**, never generation: the 2-choice prompt
already offered both options correctly, so every prediction on disk is
valid. Only cat-5 rows need their gold/references corrected, their six
surface metrics recomputed, and the LLM-judge verdict refreshed. Categories
1-4 are untouched.

Usage::

    python -m costrag.experiments.rescore_cat5 --stamp 20260518-090852
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from costrag.backends.embedder import SentenceTransformerEmbedder
from costrag.backends.openai_client import OpenAIClient
from costrag.data.locomo_loader import load_locomo
from costrag.eval.judge import JUDGE_MODEL, LLMJudge
from costrag.experiments import _replay_common as common
from costrag.experiments.compare_methods import _METHODS, _merged_paths
from costrag.instrumentation.token_log import TokenLog

_CAT5 = 5


def _load(path: Path) -> list[dict]:
    return [
        json.loads(ln)
        for ln in path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Re-score cat-5 rows after the loader gold fix."
    )
    ap.add_argument("--stamp", required=True, help="run id under <out>/")
    ap.add_argument("--out", default="runs/compare", help="dir of per-run folders")
    ap.add_argument("--embed-model", default="all-MiniLM-L6-v2")
    ap.add_argument("--dataset", default=None, help="locomo10.json path")
    args = ap.parse_args()

    out_dir = Path(args.out)
    run_dir = out_dir / args.stamp
    if not run_dir.is_dir():
        raise SystemExit(f"run folder not found: {run_dir}")

    # Corrected cat-5 gold/references, keyed by qa_id (from the fixed loader).
    gold: dict[str, object] = {}
    for conv in load_locomo(args.dataset):
        for qa in conv.qa:
            if qa.category == _CAT5:
                gold[qa.qa_id] = qa
    print(f"loaded corrected cat-5 gold for {len(gold)} questions")

    embedder = SentenceTransformerEmbedder(args.embed_model)
    judge_log = TokenLog(run_dir / "usage-judge-rescore.jsonl")
    judge_llm = OpenAIClient(
        model=JUDGE_MODEL,
        token_log=judge_log,
        api_key=os.getenv("OPENAI_API_KEY"),
        default_temperature=0.0,
    )
    judge = LLMJudge(judge_llm, out_dir / "judge_cache.jsonl")

    for method in _METHODS:
        rp, _ = _merged_paths(out_dir, method, args.stamp)
        if not rp.exists():
            print(f"[{method}] no result file — skipped")
            continue
        rows = _load(rp)
        cat5_rows = [r for r in rows if r.get("category") == _CAT5]
        if not cat5_rows:
            print(f"[{method}] no cat-5 rows — skipped")
            continue

        fixed = 0
        for r in cat5_rows:
            qa = gold.get(r["qa_id"])
            if qa is None:
                print(f"  [{method}][{r['qa_id']}] WARNING: no corrected gold")
                continue
            r["gold"] = qa.answer
            r["references"] = list(qa.references)
            r.update(common.score_prediction(r.get("prediction", ""), qa, embedder))
            fixed += 1

        # Refresh the LLM-judge verdict against the corrected gold. The judge
        # cache keys on (judge, question, gold, prediction); the gold changed,
        # so these are genuine cache misses (deduplicated across methods).
        common.judge_results(cat5_rows, judge)

        with open(rp, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[{method}] re-scored {fixed} cat-5 rows -> {rp.name}")

    judge_log.close()
    print(f"\njudge LLM calls (cache misses): {judge.calls}")
    print(f"Now run: python -m costrag.experiments.regen_summary --stamp {args.stamp}")


if __name__ == "__main__":
    main()
