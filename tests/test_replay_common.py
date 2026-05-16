"""Unit tests for the shared replay plumbing (summary table schema)."""

from __future__ import annotations

from pathlib import Path

from costrag.experiments import _replay_common as common


def _result(method_cat: int, f1: float) -> dict:
    return {
        "token_f1": f1,
        "exact_match": 0.0,
        "rouge_l": f1,
        "rouge_2": f1,
        "bert_f1": None,
        "sbert_sim": f1,
        "category": method_cat,
        "abstained": False,
        "errored": False,
    }


def test_summary_table_has_method_column(tmp_path: Path):
    table = tmp_path / "summary_table.md"
    results = [_result(1, 0.5), _result(2, 0.3)]
    common.write_summary_table(
        results,
        method="amem",
        model="gpt-4o-mini",
        l_max=0,
        stamp="20260516-000000",
        results_path=Path("results-amem.jsonl"),
        usage_path=tmp_path / "missing-usage.jsonl",
        table_path=table,
    )
    lines = table.read_text(encoding="utf-8").splitlines()
    header_cells = [c.strip() for c in lines[0].strip("|").split("|")]
    assert header_cells[0] == "Timestamp"
    assert header_cells[1] == "Method"
    row_cells = [c.strip() for c in lines[2].strip("|").split("|")]
    assert row_cells[1] == "amem"


def test_summary_table_appends_matching_schema(tmp_path: Path):
    table = tmp_path / "summary_table.md"
    kw = dict(
        model="gpt-4o-mini",
        l_max=0,
        stamp="20260516-000000",
        results_path=Path("r.jsonl"),
        usage_path=tmp_path / "missing.jsonl",
        table_path=table,
    )
    common.write_summary_table([_result(1, 0.5)], method="baseline", **kw)
    common.write_summary_table([_result(1, 0.4)], method="amem", **kw)
    data_rows = [
        ln for ln in table.read_text().splitlines() if ln.startswith("|") and "---" not in ln
    ][1:]
    assert len(data_rows) == 2
    assert [r.strip("|").split("|")[1].strip() for r in data_rows] == ["baseline", "amem"]
