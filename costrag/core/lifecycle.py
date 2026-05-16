"""Access-Driven Materialization (ADM).

The ``MaterializationScheduler`` defers expensive write-side LLM calls
(per-node question generation, per-note link relation judgment) until
the corresponding node demonstrates value through actual access:

* **Tree nodes**: question set Q_v is generated only when the node has
  appeared in a retrieval shortlist ``k_mat`` times (default 2).
* **Memory notes**: link relations are judged only when the controller
  selects the note as a ``READ_DEPTH`` source (single-hit trigger).

The asymmetric trigger design — strong trigger (``k_mat=1``) for high-
signal access events (depth selection), weak trigger (``k_mat≥2``) for
low-signal events (shortlist hit) — is a CostRAG contribution. See
DESIGN.md §4.3.

This module is intentionally LLM-agnostic: the scheduler accepts an
``LLMClient`` (or any callable matching the protocol) and emits stage-
tagged calls via the standard cost-logging path.
"""

from __future__ import annotations

from typing import Callable, Protocol

from costrag.core.types import MemoryNote, NodeState, TreeNode
from costrag.instrumentation.stage_tag import stage_tag


# ---------------------------------------------------------------------------
# LLM client protocol used by the scheduler
# ---------------------------------------------------------------------------


class _MaterializerLLM(Protocol):
    """Minimal protocol required by ADM. Implemented by ``LLMClient``."""

    def generate_questions(self, text: str, n: int = 5) -> list[str]: ...

    def embed_batch(self, texts: list[str]) -> list[list[float]]: ...

    def judge_links(self, text: str, candidate_texts: list[str]) -> dict[str, str]: ...


# ---------------------------------------------------------------------------
# Scheduler
# ---------------------------------------------------------------------------


class MaterializationScheduler:
    """Decide when to invoke LLM materialization on a node or note.

    Parameters
    ----------
    llm           : An object implementing ``_MaterializerLLM``.
    k_mat         : Threshold of retrieval hits before tree-node question
                    materialization. Default 2.
    n_questions   : Number of hypothetical questions to generate per
                    node. Default 5.
    enable_questions : If False, the answerability channel is *globally*
                       ablated (no materialization ever happens for tree
                       nodes). Set this based on the E1 result.
    enable_links     : If False, link materialization is disabled
                       entirely (memory notes never get LLM-judged
                       relations).
    """

    def __init__(
        self,
        llm: _MaterializerLLM,
        k_mat: int = 2,
        n_questions: int = 5,
        enable_questions: bool = True,
        enable_links: bool = True,
    ) -> None:
        self.llm = llm
        self.k_mat = k_mat
        self.n_questions = n_questions
        self.enable_questions = enable_questions
        self.enable_links = enable_links

        # Counters useful for paper attribution and tests
        self.stats = {
            "question_materializations": 0,
            "link_materializations": 0,
            "hits_total": 0,
            "depth_total": 0,
        }

    # ------------------------------------------------------------------
    # Tree node: question materialization
    # ------------------------------------------------------------------

    def on_hit(self, node: TreeNode) -> bool:
        """Record a retrieval hit; materialize if the threshold is met.

        Returns
        -------
        bool
            True if this call materialized the node (LLM was invoked).
            False if the node was already materialized, the threshold
            was not yet reached, or the channel is globally disabled.
        """
        if not self.enable_questions:
            return False
        self.stats["hits_total"] += 1
        node.hit_count += 1
        if node.state == NodeState.MATERIALIZED:
            return False
        if node.hit_count < self.k_mat:
            return False
        # Materialize now (synchronous)
        with stage_tag("qgen", node_id=node.id):
            questions = self.llm.generate_questions(node.text, n=self.n_questions)
            embeds = self.llm.embed_batch(questions)
        node.questions = questions
        node.question_embeds = embeds
        node.state = NodeState.MATERIALIZED
        self.stats["question_materializations"] += 1
        return True

    # ------------------------------------------------------------------
    # Memory note: link materialization (triggered on READ_DEPTH)
    # ------------------------------------------------------------------

    def on_read_depth(
        self,
        note: MemoryNote,
        candidate_text_lookup: Callable[[str], str],
    ) -> bool:
        """Materialize ``note.links`` if not yet done.

        ``candidate_text_lookup`` is a callback to resolve a candidate
        ID to its text. Decoupling allows the scheduler to remain
        ignorant of the surrounding memory store API.

        Returns
        -------
        bool
            True if this call materialized the note's links.
        """
        if not self.enable_links:
            return False
        self.stats["depth_total"] += 1
        if note.links is not None:
            return False
        candidate_texts = [candidate_text_lookup(cid) for cid in note.candidates]
        with stage_tag("link_judge", note_id=note.id):
            judged = self.llm.judge_links(note.text, candidate_texts)
        note.links = judged
        note.state = NodeState.MATERIALIZED
        self.stats["link_materializations"] += 1
        return True

    # ------------------------------------------------------------------
    # Reporting
    # ------------------------------------------------------------------

    def snapshot_stats(self) -> dict[str, int]:
        """Return a copy of the scheduler's attribution counters."""
        return dict(self.stats)
