"""One-shot: regenerate summary_table.md from runs/compare/latest/ (flat-named).

The ``latest/`` directory holds results/usage files named
``results-{method}-{model}.jsonl`` / ``usage-{method}-{model}.jsonl``
(one row per (method, model) instead of per-stamp). This script reproduces
``regen_summary.py``'s output across all three target models in a single
table.

Usage::

    python -m costrag.experiments.regen_summary_latest
"""

from __future__ import annotations

import json
from pathlib import Path

from costrag.experiments import _replay_common as common
from costrag.experiments.compare_methods import _BACKBONES, _METHODS

_REPO_ROOT = Path(__file__).resolve().parents[2]
_LATEST = _REPO_ROOT / "runs" / "compare" / "latest"

_MODELS = ("deepseek-v4-flash", "deepseek-v4-pro", "gpt-4o-mini")


def _load(path: Path) -> list[dict]:
    return [
        json.loads(ln)
        for ln in path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]


def _backbone_of(model: str) -> str:
    for name, bk in _BACKBONES.items():
        if bk["model"] == model:
            return name
    return model


def main() -> None:
    summary_path = _REPO_ROOT / "runs" / "compare" / "latest" / "summary_table.md"
    compact_path = _REPO_ROOT / "runs" / "compare" / "latest" / "summary_compact.md"
    for p in (summary_path, compact_path):
        if p.exists():
            p.unlink()

    written = 0
    for model in _MODELS:
        for method in _METHODS:
            rp = _LATEST / f"results-{method}-{model}.jsonl"
            up = _LATEST / f"usage-{method}-{model}.jsonl"
            if not rp.exists():
                print(f"[{model}/{method}] no result file — skipped")
                continue
            results = _load(rp)
            if not results:
                print(f"[{model}/{method}] empty result file — skipped")
                continue

            backbone = _backbone_of(model)
            stamp = f"latest-{model}"

            common.write_summary_table(
                results,
                method=method,
                model=model,
                l_max=3 if method == "ours" else 0,
                stamp=stamp,
                results_path=rp,
                usage_path=up,
                backbone=backbone,
                table_path=summary_path,
            )
            common.write_compact_table(
                results,
                method=method,
                model=model,
                stamp=stamp,
                usage_path=up,
                backbone=backbone,
                table_path=compact_path,
            )
            written += 1
            print(f"[{model}/{method}] {len(results)} rows -> row appended")

    print(f"\nwrote {written} rows")
    print(f"  {summary_path}")
    print(f"  {compact_path}")


if __name__ == "__main__":
    main()
