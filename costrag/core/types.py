"""Core dataclasses for CostRAG.

All types here are pure data — no LLM, no embedder, no I/O. This module is
the canonical place to look at the data model.

Design notes
------------
* ``TreeNode`` and ``MemoryNote`` both carry a ``state`` field that drives
  ADM (Access-Driven Materialization). Lazy fields are typed as ``Optional``
  and remain ``None`` until materialization.
* ``ChannelScore`` carries the per-candidate scores from all admissible
  channels. Min-fusion is implemented in ``costrag.core.score``.
* ``GateDecision`` records the output of ``ScoreGate.decide()``; the
  ``reason`` field is a string tag like ``"R2_saturation"`` for audit.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


# ---------------------------------------------------------------------------
# Lifecycle states (ADM)
# ---------------------------------------------------------------------------


class NodeState(str, Enum):
    """Lifecycle state of any retrievable unit (tree node or memory note).

    Transition is one-way: LIGHTWEIGHT → MATERIALIZED. Reversal is not
    supported in this version; future work may add LRU-style eviction.
    """

    LIGHTWEIGHT = "lightweight"
    MATERIALIZED = "materialized"


# ---------------------------------------------------------------------------
# Hybrid RAPTOR tree node
# ---------------------------------------------------------------------------


@dataclass
class TreeNode:
    """A node in the Hybrid RAPTOR tree.

    Eager fields are populated at build time; lazy fields are filled by
    ``MaterializationScheduler`` on the ``k_mat``-th retrieval hit.

    Attributes
    ----------
    id          : Unique node identifier (UUID or path-style).
    text        : The summary (internal node) or chunk (leaf) content.
    embedding   : Dense embedding of ``text``.
    keywords    : BM25-style salient terms (computed without LLM).
    level       : Tree level; 0 is leaf, higher is more abstract.
    children    : IDs of child nodes.
    state       : Current lifecycle state.
    questions   : Hypothetical questions Q_v (None if LIGHTWEIGHT or
                  ablated channels).
    question_embeds : Per-question embeddings; co-allocated with questions.
    hit_count   : Number of times this node has appeared in a retrieval
                  shortlist. Used by ADM.
    """

    id: str
    text: str
    embedding: list[float]
    keywords: list[str]
    level: int
    children: list[str] = field(default_factory=list)
    state: NodeState = NodeState.LIGHTWEIGHT
    questions: Optional[list[str]] = None
    question_embeds: Optional[list[list[float]]] = None
    hit_count: int = 0


# ---------------------------------------------------------------------------
# A-MEM-style memory note
# ---------------------------------------------------------------------------


@dataclass
class MemoryNote:
    """A long-term memory note (one per conversation turn or document chunk).

    Eager fields are populated on write; ``links`` is materialized lazily
    when the controller selects this note for ``READ_DEPTH``.

    Attributes
    ----------
    id            : Note identifier.
    text          : The original turn text or extracted span.
    time          : Unix timestamp of the originating turn.
    embedding     : Dense embedding of (text || metadata).
    keywords      : Salient terms (computed without LLM).
    metadata      : Dict of {keywords, context_summary, tags, ...} from
                    LLM extraction. May be empty in informativeness-gated
                    mode for low-info turns.
    state         : Current lifecycle state.
    candidates    : Cosine top-k candidate IDs (link candidates, eagerly
                    computed but not LLM-judged).
    links         : LIGHTWEIGHT: None. MATERIALIZED: dict mapping
                    candidate_id → relation_type (e.g. "elaborates_on",
                    "contradicts").
    hit_count     : Retrieval hit counter.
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
    hit_count: int = 0


# ---------------------------------------------------------------------------
# Channel score
# ---------------------------------------------------------------------------


@dataclass
class ChannelScore:
    """Per-candidate score from each retrieval channel.

    The ``s_ans`` field is optional because (a) the answerability channel
    may be ablated entirely (E1 result), and (b) it may be temporarily
    proxied by ``s_sem`` for LIGHTWEIGHT nodes.

    Attributes
    ----------
    s_sem    : Semantic (dense) similarity.
    s_kw     : Keyword (BM25-style) overlap.
    s_ans    : Answerability score (max over hypothetical-question
               embeddings). None if channel ablated.
    is_proxy : True when s_ans was filled in by proxying from s_sem
               because the node was LIGHTWEIGHT.
    """

    s_sem: float
    s_kw: float
    s_ans: Optional[float] = None
    is_proxy: bool = False

    def channels_present(self) -> list[float]:
        """Return the list of channels that contribute to fusion.

        A proxied answerability channel does NOT contribute to min-fusion
        — we treat it as absent, degrading gracefully to 2-channel for
        that candidate.
        """
        out = [self.s_sem, self.s_kw]
        if self.s_ans is not None and not self.is_proxy:
            out.append(self.s_ans)
        return out


# ---------------------------------------------------------------------------
# Controller actions
# ---------------------------------------------------------------------------


class Action(str, Enum):
    """The TAME controller's action set.

    Notes
    -----
    * ``READ_BREADTH`` re-runs retrieval over the index, excluding already-
      read nodes.
    * ``READ_DEPTH`` follows links from current frontier; this is the
      trigger for ADM's link materialization.
    * ``FINAL_ANSWER`` terminates and invokes the generator.
    * ``ABSTAIN`` is a soft failure mode — terminates with an explicit
      "insufficient evidence" answer.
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
    the planner LLM. ``decisive=False`` means the gate's rules R1–R4 did
    not fire and the controller must invoke the planner.

    Attributes
    ----------
    decisive : Whether the gate selected an action.
    action   : The selected action (None if decisive=False).
    reason   : Audit tag identifying which rule fired (e.g. "R2_saturation",
               "R5_ambiguous").
    """

    decisive: bool
    action: Optional[Action]
    reason: str
