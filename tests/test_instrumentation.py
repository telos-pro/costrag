"""Unit tests for cost instrumentation: JSONL log + stage tagging."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from costrag.instrumentation.stage_tag import (
    current_query_id,
    current_stage_tag,
    query_context,
    stage_tag,
)
from costrag.instrumentation.token_log import CallRecord, TokenLog


class TestStageTagContext:
    def test_no_stage_initially(self):
        assert current_stage_tag() is None
        assert current_query_id() is None

    def test_single_stage(self):
        with stage_tag("planner"):
            assert current_stage_tag() == "planner"
        assert current_stage_tag() is None

    def test_nested_stages(self):
        with stage_tag("outer"):
            assert current_stage_tag() == "outer"
            with stage_tag("inner"):
                assert current_stage_tag() == "inner"
            assert current_stage_tag() == "outer"
        assert current_stage_tag() is None

    def test_query_context(self):
        with query_context("q42"):
            assert current_query_id() == "q42"
            with query_context("q43"):
                assert current_query_id() == "q43"
            assert current_query_id() == "q42"


class TestTokenLog:
    def test_round_trip(self, tmp_path: Path):
        path = tmp_path / "usage.jsonl"
        log = TokenLog(path)
        rec = CallRecord(
            timestamp=1.0,
            query_id="q1",
            stage="planner",
            model="claude-sonnet-4-6",
            tier="frontier_balanced",
            tokens_in=100,
            tokens_out=50,
            latency_ms=120.0,
            mechanism_tags=["SGT_fall_through_R5"],
        )
        log.append(rec)
        log.close()

        records = list(TokenLog.read(path))
        assert len(records) == 1
        assert records[0]["query_id"] == "q1"
        assert records[0]["stage"] == "planner"
        assert records[0]["mechanism_tags"] == ["SGT_fall_through_R5"]

    def test_multiple_records(self, tmp_path: Path):
        path = tmp_path / "usage.jsonl"
        log = TokenLog(path)
        for i in range(5):
            log.append(CallRecord(
                timestamp=float(i), query_id=f"q{i}", stage="planner",
                model="mock", tier="free", tokens_in=10, tokens_out=5,
                latency_ms=1.0,
            ))
        log.close()
        records = list(TokenLog.read(path))
        assert len(records) == 5
        # Verify ordering preserved
        assert [r["query_id"] for r in records] == [f"q{i}" for i in range(5)]

    def test_write_mode_replaces_stale_run(self, tmp_path: Path):
        path = tmp_path / "usage.jsonl"
        path.write_text('{"query_id":"stale"}\n', encoding="utf-8")
        TokenLog(path, mode="w").close()
        assert path.read_text(encoding="utf-8") == ""
