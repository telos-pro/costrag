from costrag.experiments.memoryagentbench_analysis import (
    _history_cluster,
    history_paired_diff,
)


def test_history_paired_diff_weights_histories_not_question_count():
    rows_a = [
        {"conv_id": "h1", "qa_id": "q1", "score": 1},
        {"conv_id": "h1", "qa_id": "q2", "score": 1},
        {"conv_id": "h2", "qa_id": "q3", "score": 0},
    ]
    rows_b = [
        {"conv_id": "h1", "qa_id": "q1", "score": 0},
        {"conv_id": "h1", "qa_id": "q2", "score": 0},
        {"conv_id": "h2", "qa_id": "q3", "score": 1},
    ]

    result = history_paired_diff(rows_a, rows_b, "score")

    assert result["diff"] == 0.0
    assert result["histories"] == 2
    assert result["questions"] == 3
    assert _history_cluster("mab_eventqa_65536_03") == _history_cluster(
        "mab_eventqa_131072_03"
    )
    assert _history_cluster("mab_factconsolidation_mh_64k_00") == _history_cluster(
        "mab_factconsolidation_sh_64k_00"
    )
