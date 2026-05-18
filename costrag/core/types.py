"""Core dataclasses for CostRAG.

All types here are pure data — no LLM, no embedder, no I/O. This module is
the canonical place to look at the data model.

Design notes
------------
* CostRAG is a **two-channel** system (DESIGN v0.2): retrieval fuses a
  semantic and a keyword channel. There is no answerability channel.
* ``MemoryNote.links`` is the single lazy field driving ADM: ``None``
  while ``LIGHTWEIGHT``, a ``{candidate_id: relation}`` dict once the
  link judge runs on the first ``READ_DEPTH`` access. Tree nodes have no
  lazy field — ADM acts only on the memory scenario (DESIGN §4.2).
* ``ChannelScore`` carries the two per-candidate channel scores; fusion
  is implemented in ``costrag.core.score``.
* ``GateDecision`` records the output of ``ScoreGate.decide()``; ``reason``
  is an audit tag like ``"R2_saturation"``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


# ---------------------------------------------------------------------------
# Lifecycle state (ADM)
# ---------------------------------------------------------------------------


class NodeState(str, Enum):
    """Lifecycle state of a memory note.

    Transition is one-way: LIGHTWEIGHT → MATERIALIZED (links judged).
    """

    LIGHTWEIGHT = "lightweight"
    MATERIALIZED = "materialized"


# ---------------------------------------------------------------------------
# Hybrid RAPTOR tree node
# ---------------------------------------------------------------------------


@dataclass
class TreeNode:
    """A node in the Hybrid RAPTOR tree.

    All fields are populated at build time. With the answerability channel
    dropped, tree nodes carry no lazy field (DESIGN §4.2).

    Attributes
    ----------
    id        : Unique node identifier.
    text      : The summary (internal node) or chunk (leaf) content.
    embedding : Dense embedding of ``text``.
    keywords  : Salient terms for the keyword channel (no LLM).
    level     : Tree level; 0 is leaf, higher is more abstract.
    children  : IDs of child nodes.
    """

    id: str
    text: str
    embedding: list[float]
    keywords: list[str]
    level: int
    children: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# A-MEM-style memory note
# ---------------------------------------------------------------------------


@dataclass
class MemoryNote:
    """A long-term memory note (one per conversation turn).

    Eager fields are populated on write; ``links`` is materialized lazily
    when the controller selects this note for ``READ_DEPTH`` (ADM).

    Attributes
    ----------
    id         : Note identifier.
    text       : The original turn text.
    time       : Timestamp of the originating turn.
    embedding  : Dense embedding of (text || metadata).
    keywords   : Salient terms (no LLM).
    metadata   : Dict of {keywords, context, tags} from LLM extraction;
                 may be empty for low-information turns.
    state      : Current lifecycle state.
    candidates : Cosine top-k link-candidate IDs (eagerly computed, not
                 LLM-judged).
    links      : LIGHTWEIGHT → None. MATERIALIZED → {candidate_id:
                 relation_type}.
    """

    id: str
    text: str
    time: float
    embedding: list[float]
    keywords: list[str] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)
    state: NodeState = NodeState.LIGHTWEIGHT
    candidates: list[str] = field(default_factory=list)
    links: Optional[dict[str, str]] = None


# ---------------------------------------------------------------------------
# Channel score
# ---------------------------------------------------------------------------


@dataclass
class ChannelScore:
    """Per-candidate two-channel retrieval scores.

    Attributes
    ----------
    s_sem : Semantic (dense) similarity.
    s_kw  : Keyword (BM25-style) overlap.

    Fusion (``min_fusion`` / ``softmin_fusion``) and per-query
    normalization are in ``costrag.core.score``.
    """

    s_sem: float
    s_kw: float


# ---------------------------------------------------------------------------
# Controller actions
# ---------------------------------------------------------------------------


class Action(str, Enum):
    """The CostRAG controller's action set.

    * ``READ_BREADTH`` re-runs retrieval and reads new candidates into X.
    * ``READ_DEPTH`` reads the frontier and follows links (ADM trigger).
    * ``FINAL_ANSWER`` terminates and invokes the generator.
    * ``ABSTAIN`` terminates with an explicit "insufficient evidence".
    """

    READ_BREADTH = "read_breadth"
    READ_DEPTH = "read_depth"
    FINAL_ANSWER = "final_answer"
    ABSTAIN = "abstain"


# ---------------------------------------------------------------------------
# Gate decision
# ---------------------------------------------------------------------------


@dataclass
class GateDecision:
    """Output of ``ScoreGate.decide()``.

    ``decisive=True`` means the gate selected an action without consulting
    the planner LLM. ``decisive=False`` means rules R1–R4 did not fire and
    the controller must invoke the planner.

    Attributes
    ----------
    decisive : Whether the gate selected an action.
    action   : The selected action (None if decisive=False).
    reason   : Audit tag identifying which rule fired.
    """

    decisive: bool
    action: Optional[Action]
    reason: str
