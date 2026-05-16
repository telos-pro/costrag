"""Core protocol layer for CostRAG.

This subpackage contains all the protocol-level primitives that do NOT
depend on any specific LLM, embedder, or dataset. The idea is that the
entire CostRAG specification can be reasoned about — and unit-tested —
without invoking any external model.

Modules
-------
* ``types``       — dataclasses for nodes, notes, scores, actions, gate decisions
* ``score``       — channel fusion (min-fusion, optional softmin)
* ``gate``        — SGT (Score-Gated Termination) rule implementation
* ``lifecycle``   — ADM (Access-Driven Materialization) state machine + scheduler
* ``budget``      — per-call cost computation (tokens × prices)
* ``trajectory``  — audit log dataclass for controller traces
"""

from costrag.core.types import (
    Action,
    ChannelScore,
    GateDecision,
    MemoryNote,
    NodeState,
    TreeNode,
)

__all__ = [
    "Action",
    "ChannelScore",
    "GateDecision",
    "MemoryNote",
    "NodeState",
    "TreeNode",
]
