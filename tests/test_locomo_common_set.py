import json

from scripts.analyze_locomo_common_set import (
    METHODS,
    analyze,
    cluster_bootstrap_diff_ci,
)


def test_analysis_uses_only_rows_valid_for_every_method(tmp_path):
    for method in METHODS:
        rows = [
            {"qa_id": "shared", "conv_id": "c0", "token_f1": 1.0, "judge_correct": True},
            {"qa_id": f"only-{method}", "conv_id": "c1", "token_f1": 0.0, "judge_correct": False},
        ]
        (tmp_path / f"results-{method}.jsonl").write_text(
            "\n".join(json.dumps(row) for row in rows) + "\n"
        )
    (tmp_path / "usage-ours.jsonl").write_text(json.dumps({"model": "test-model"}) + "\n")

    report = "\n".join(analyze(tmp_path))

    assert "Common valid QA IDs: **1**" in report
    assert "| ours | 2 | 1.0000 | 1.0000 |" in report


def test_analysis_can_replace_only_costrag_results(tmp_path):
    row = {"qa_id": "q0", "conv_id": "c0", "token_f1": 0.0, "judge_correct": False}
    for method in METHODS:
        (tmp_path / f"results-{method}.jsonl").write_text(json.dumps(row) + "\n")
    (tmp_path / "usage-ours.jsonl").write_text(json.dumps({"model": "test-model"}) + "\n")
    revised = tmp_path / "revised-ours.jsonl"
    revised.write_text(json.dumps({**row, "token_f1": 1.0, "judge_correct": True}) + "\n")

    report = "\n".join(analyze(tmp_path, revised))

    assert f"CostRAG source: `{revised}`" in report
    assert "| ours | 1 | 1.0000 | 1.0000 |" in report


def test_cluster_bootstrap_keeps_questions_in_their_conversation():
    rows_a = {
        "q0": {"conv_id": "c0", "token_f1": 1.0, "judge_correct": True},
        "q1": {"conv_id": "c0", "token_f1": 1.0, "judge_correct": True},
        "q2": {"conv_id": "c1", "token_f1": 0.0, "judge_correct": False},
    }
    rows_b = {
        "q0": {"conv_id": "c0", "token_f1": 0.0, "judge_correct": False},
        "q1": {"conv_id": "c0", "token_f1": 0.0, "judge_correct": False},
        "q2": {"conv_id": "c1", "token_f1": 1.0, "judge_correct": True},
    }

    point, lo, hi = cluster_bootstrap_diff_ci(rows_a, rows_b, list(rows_a), "f1")

    assert point == 1 / 3
    assert lo == -1.0
    assert hi == 1.0
