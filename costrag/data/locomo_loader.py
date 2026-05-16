"""LoCoMo dataset loader (stub).

LoCoMo (``locomo10`` subset) consists of long-conversation dialogues
plus a per-dialogue QA bank with five categories: multi-hop, temporal,
open-domain, single-hop, adversarial.

Full implementation:

* ``load_turns(path)`` — yield ``(turn_id, text, time, speaker)`` for
  ingestion into ``MemoryStore``.
* ``load_queries(path, n_balanced=150)`` — yield ``(query_id, text,
  gold_answers, category)`` for evaluation; ``n_balanced=150`` matches
  the existing paper's experimental protocol.

Stubbed here; Week 2 implementation reuses any existing thesis-code
loader.
"""

from __future__ import annotations

from typing import Iterator


def load_turns(path: str) -> Iterator[tuple[str, str, float, str]]:
    raise NotImplementedError("load_turns — implement in Week 2")


def load_queries(
    path: str,
    n_balanced: int = 150,
) -> Iterator[tuple[str, str, list[str], str]]:
    raise NotImplementedError("load_queries — implement in Week 2")
