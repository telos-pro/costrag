from costrag.data.memoryagentbench_loader import _rows_to_conversations


def test_memoryagentbench_rows_keep_history_and_qa_grouping():
    rows = [
        {
            "context": "first fact\nsecond fact that crosses the chunk boundary",
            "questions": ["q1", "q2"],
            "answers": [["a1", "alias"], ["a2"]],
            "metadata": {
                "source": "eventqa_65536",
                "qa_pair_ids": ["event-1", "event-2"],
            },
        },
        {
            "context": "ignored",
            "questions": ["q"],
            "answers": [["a"]],
            "metadata": {"source": "ruler_qa1_197K"},
        },
    ]

    conversations = _rows_to_conversations(
        rows, source_prefixes=("eventqa_",), chunk_chars=20
    )

    assert len(conversations) == 1
    conv = conversations[0]
    assert conv.conv_id == "mab_eventqa_65536_00"
    assert "".join("".join(turn.text.split()) for turn in conv.turns) == "".join(
        rows[0]["context"].split()
    )
    assert [qa.qa_id for qa in conv.qa] == [
        "mab_eventqa_65536_00_event-1",
        "mab_eventqa_65536_00_event-2",
    ]
    assert conv.qa[0].references == ["a1", "alias"]
