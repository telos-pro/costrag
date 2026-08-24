"""Access-Driven Materialization (ADM).

The ``MaterializationScheduler`` defers A-MEM's per-note **link-relation
judgment** until the controller selects the note as a ``READ_DEPTH``
source. The default is a single-hit trigger; higher thresholds are exposed
for sensitivity runs.

With the answerability channel dropped (DESIGN v0.2), ADM acts **only on
memory-note links**; there is no tree-node materialization. ADM is a
memory-scenario mechanism (DESIGN §4.2).

This module is intentionally LLM-agnostic: the scheduler accepts any
object implementing ``_MaterializerLLM`` and emits stage-tagged calls via
the standard cost-logging path.
"""

from __future__ import annotations

from typing import Callable, Protocol

from costrag.core.types import MemoryNote, NodeState
from costrag.instrumentation.stage_tag import stage_tag


# ---------------------------------------------------------------------------
# LLM client protocol used by the scheduler
# ---------------------------------------------------------------------------


class _MaterializerLLM(Protocol):
    """Minimal protocol required by ADM. Implemented by ``LLMClient``."""

    def judge_links(self, text: str, candidate_texts: list[str]) -> dict[str, str]: ...


# ---------------------------------------------------------------------------
# Scheduler
# ---------------------------------------------------------------------------


class MaterializationScheduler:
    """Decide when to invoke LLM link materialization on a memory note.

    Parameters
    ----------
    llm          : An object implementing ``_MaterializerLLM``.
    enable_links : If False, link materialization is disabled entirely
                   (memory notes never get LLM-judged relations).
    k_mat        : Materialize on this note's k-th depth access. The paper
                   uses 1 so every requested depth traversal sees links.
    """

    def __init__(
        self,
        llm: _MaterializerLLM,
        enable_links: bool = True,
        k_mat: int = 1,
    ) -> None:
        if k_mat < 1:
            raise ValueError("k_mat must be at least 1")
        self.llm = llm
        self.enable_links = enable_links
        self.k_mat = k_mat
        self._depth_hits: dict[str, int] = {}

        # Counters useful for paper attribution and tests.
        #
        # Invariant: ``depth_total`` counts *every* READ_DEPTH access
        # attempt handled by ``on_read_depth`` — regardless of whether
        # links are enabled and regardless of whether the note was
        # already materialized (re-hit). ``link_materializations`` counts
        # only the first-time judge invocations. Hence
        # ``link_materializations / depth_total`` is a well-defined
        # materialization rate over all depth accesses.
        #
        # ``judge_remap_drops`` counts depth accesses where the LLM
        # returned a number of judged keys != number of candidates
        # (parse/truncation failure); such mismatches silently drop links
        # in the remap below, so they are surfaced here for observability.
        self.stats = {
            "link_materializations": 0,
            "depth_total": 0,
            "judge_remap_drops": 0,
        }

    # ------------------------------------------------------------------
    # Memory note: link materialization (triggered on READ_DEPTH)
    # ------------------------------------------------------------------

    def on_read_depth(
        self,
        note: MemoryNote,
        candidate_text_lookup: Callable[[str], str],
    ) -> bool:
        """Materialize ``note.links`` if not yet done.

        ``candidate_text_lookup`` resolves a candidate ID to its text,
        keeping the scheduler ignorant of the memory store's API.

        Returns
        -------
        bool
            True if this call materialized the note's links.
        """
        # Count every depth-read attempt before any early-out, so the
        # counter has a consistent meaning (see __init__ invariant).
        self.stats["depth_total"] += 1
        if not self.enable_links:
            return False
        if note.links is not None:
            return False
        self._depth_hits[note.id] = self._depth_hits.get(note.id, 0) + 1
        if self._depth_hits[note.id] < self.k_mat:
            return False

        candidate_texts = [candidate_text_lookup(cid) for cid in note.candidates]
        with stage_tag("link_judge", note_id=note.id):
            judged = self.llm.judge_links(note.text, candidate_texts)
        # ``judge_links`` keys its result by candidate *index* ("0","1",...).
        # Remap those to candidate note IDs, and drop "unrelated" links so
        # READ_DEPTH only follows semantically meaningful neighbours.
        #
        # A judged-key count != candidate count signals a parse or
        # output-truncation failure: some links are silently dropped by
        # the remap. Record it so such failures are observable.
        valid_keys = [
            i for i in judged
            if str(i).isdigit() and int(i) < len(note.candidates)
        ]
        if len(valid_keys) != len(note.candidates):
            self.stats["judge_remap_drops"] += 1
        note.links = {
            note.candidates[int(i)]: rel
            for i, rel in judged.items()
            if str(i).isdigit()
            and int(i) < len(note.candidates)
            and rel != "unrelated"
        }
        note.state = NodeState.MATERIALIZED
        self.stats["link_materializations"] += 1
        return True

    # ------------------------------------------------------------------
    # Reporting
    # ------------------------------------------------------------------

    def snapshot_stats(self) -> dict[str, int]:
        """Return a copy of the scheduler's attribution counters."""
        return dict(self.stats)
