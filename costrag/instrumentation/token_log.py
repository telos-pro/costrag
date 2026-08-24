"""Append-only JSONL token log.

Every LLM call writes one line. The schema is fixed and forward-
compatible: new fields may be added but existing fields must not change
semantics.

Schema (one JSON object per line)::

    {
      "timestamp": 1715750400.123,
      "query_id": "locomo10_q42",
      "stage": "planner",
      "model": "claude-sonnet-4-6",
      "tier": "frontier_balanced",
      "tokens_in": 1850,
      "tokens_out": 320,
      "latency_ms": 1240.5,
      "mechanism_tags": ["SGT_fall_through_R5"]
    }

All fields except ``mechanism_tags`` are required.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import IO, Iterator


@dataclass
class CallRecord:
    """A single LLM call record."""

    timestamp: float
    query_id: str
    stage: str
    model: str
    tier: str
    tokens_in: int
    tokens_out: int
    latency_ms: float
    mechanism_tags: list[str] = field(default_factory=list)


class TokenLog:
    """Append-only JSONL writer + reader.

    Usage
    -----
    >>> log = TokenLog("/tmp/usage.jsonl")
    >>> log.append(CallRecord(...))
    >>> log.close()
    >>> records = list(TokenLog.read("/tmp/usage.jsonl"))

    The writer flushes on every ``append`` so partial logs are usable
    even if the process is killed mid-run.
    """

    def __init__(self, path: str | Path, mode: str = "a") -> None:
        if mode not in {"a", "w"}:
            raise ValueError("TokenLog mode must be 'a' or 'w'")
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fp: IO[str] | None = open(self.path, mode, encoding="utf-8")

    def append(self, record: CallRecord) -> None:
        if self._fp is None:
            raise RuntimeError("TokenLog is closed")
        line = json.dumps(asdict(record), ensure_ascii=False)
        self._fp.write(line + "\n")
        self._fp.flush()

    def close(self) -> None:
        if self._fp is not None:
            self._fp.close()
            self._fp = None

    def __del__(self) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Reading (static)
    # ------------------------------------------------------------------

    @staticmethod
    def read(path: str | Path) -> Iterator[dict]:
        """Yield each record as a dict. Useful for analysis scripts."""
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                yield json.loads(line)
