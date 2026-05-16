"""Cost instrumentation: JSONL logging + stage-tag context manager.

CostRAG's cost reporting is **decoupled** from execution. Every LLM call
writes a structured ``CallRecord`` to an append-only JSONL log; post-hoc
analysis tools (``costrag analyze``, ``costrag report``) operate purely
on these logs.

This design gives us three properties:

1. **Re-pricing without re-running**: change the pricing table, replay
   the log, get new $-cost numbers — no LLM calls re-issued.
2. **Cross-experiment comparison**: any two runs are directly comparable
   by reading their logs side-by-side.
3. **Audit trail**: a single ``usage.jsonl`` is enough to reconstruct
   the full cost decomposition of a paper table.

Inspired by STELA's ``usage_log`` and RTK's ``rtk gain``.
"""

from costrag.instrumentation.stage_tag import (
    current_query_id,
    current_stage_tag,
    query_context,
    stage_tag,
)
from costrag.instrumentation.token_log import CallRecord, TokenLog

__all__ = [
    "CallRecord",
    "TokenLog",
    "current_query_id",
    "current_stage_tag",
    "query_context",
    "stage_tag",
]
