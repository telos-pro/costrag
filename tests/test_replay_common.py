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
        backbone="gpt-4o-mini",
        table_path=table,
    )
    lines = table.read_text(encoding="utf-8").splitlines()
    header_cells = [c.strip() for c in lines[0].strip("|").split("|")]
    assert header_cells[0] == "Timestamp"
    assert header_cells[1] == "Backbone"
    assert header_cells[2] == "Method"
    row_cells = [c.strip() for c in lines[2].strip("|").split("|")]
    assert row_cells[1] == "gpt-4o-mini"
    assert row_cells[2] == "amem"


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
    assert [r.strip("|").split("|")[2].strip() for r in data_rows] == ["baseline", "amem"]


def test_summary_table_bolds_ours_as_costrag(tmp_path: Path):
    """The 'ours' pipeline renders as a bold **CostRAG** Method cell."""
    table = tmp_path / "summary_table.md"
    common.write_summary_table(
        [_result(1, 0.7)],
        method="ours",
        model="gpt-4o-mini",
        l_max=3,
        stamp="20260516-000000",
        results_path=Path("r.jsonl"),
        usage_path=tmp_path / "missing.jsonl",
        table_path=table,
    )
    row_cells = [
        c.strip()
        for ln in table.read_text().splitlines()
        if ln.startswith("|") and "---" not in ln and "Method" not in ln
        for c in ln.strip("|").split("|")
    ]
    assert row_cells[2] == "**CostRAG**"


def test_summary_table_has_no_cumulative_llm_column(tmp_path: Path):
    """The confusing run-cumulative 'LLM s' column is gone; only the
    per-query latency column remains."""
    table = tmp_path / "summary_table.md"
    common.write_summary_table(
        [_result(1, 0.5)],
        method="amem",
        model="gpt-4o-mini",
        l_max=0,
        stamp="20260516-000000",
        results_path=Path("r.jsonl"),
        usage_path=tmp_path / "missing.jsonl",
        table_path=table,
    )
    header = table.read_text().splitlines()[0]
    assert "LLM s" not in header
    assert "LLM Latency/Q (s)" in header


def test_compact_table_schema_and_bold(tmp_path: Path):
    """The compact table carries the core columns and bolds the ours row."""
    table = tmp_path / "summary_compact.md"
    results = [_result(1, 0.6), _result(2, 0.4), _result(3, 0.5), _result(5, 0.3)]
    common.write_compact_table(
        results,
        method="ours",
        model="gpt-4o-mini",
        stamp="20260516-000000",
        usage_path=tmp_path / "missing.jsonl",
        backbone="gpt-4o-mini",
        table_path=table,
    )
    lines = table.read_text(encoding="utf-8").splitlines()
    header_cells = [c.strip() for c in lines[0].strip("|").split("|")]
    for col in (
        "Judge Acc",
        "Overall F1",
        "$/Query",
        "LLM Latency/Q (s)",
        "Multi-Hop ROUGE-L",
        "Adversarial ROUGE-L",
    ):
        assert col in header_cells
    row_cells = [c.strip() for c in lines[2].strip("|").split("|")]
    assert row_cells[2] == "**CostRAG**"

