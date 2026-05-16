"""Naive RAG baseline — flat dense top-k retrieval + a single generation.

The simplest honest baseline of the 3-way comparison: no controller loop,
no SGT score-gate, no ADM lazy materialization. Ingest is embed-only
(``MemoryStore(enable_metadata=False)``) so it issues **zero** LLM calls —
the honest naive-RAG ingest cost. The only LLM call per query is the final
answer generation.
"""

from __future__ import annotations

from costrag.backends.base import LLMClient
from costrag.backends.embedder import Embedder
from costrag.data.types import Conversation
from costrag.index.memory import MemoryStore
from costrag.instrumentation.stage_tag import stage_tag

# Shared with the A-mem adapter so both reference methods generate the
# answer with an identical prompt — a fair comparison.
GEN_PROMPT = (
    "Answer the question using only the context. Be concise.\n\n"
    "CONTEXT:\n{context}\n\nQUESTION: {question}\n\nANSWER:"
)


class NaiveRAG:
    """Flat dense top-k retrieval + single generation call.

    One instance handles one conversation: call :meth:`ingest` then
    :meth:`answer` per question.
    """

    name = "baseline"

    def __init__(self, llm: LLMClient, embedder: Embedder, *, top_k: int = 10) -> None:
        self.llm = llm
        self.embedder = embedder
        self.top_k = top_k
        self._store: MemoryStore | None = None

    def ingest(self, conv: Conversation, turn_limit: int | None = None) -> None:
        """Ingest a conversation's turns. Embed-only — no LLM calls."""
        # enable_metadata=False, llm=None => ingest never touches an LLM.
        self._store = MemoryStore(
            embedder=self.embedder, llm=None, enable_metadata=False
        )
        turns = conv.turns[:turn_limit] if turn_limit is not None else conv.turns
        n = len(turns)
        for i, turn in enumerate(turns):
            self._store.ingest(
                turn.memory_text(),
                time=float(turn.session_id) + i / max(n, 1),
                note_id=f"{conv.conv_id}_t{i}",
            )

    def answer(self, question: str, qa_id: str) -> dict:
        """Retrieve top-k, build a context block, generate one answer."""
        if self._store is None:
            raise RuntimeError("NaiveRAG.answer called before ingest()")
        with stage_tag("retrieval"):
            hits = self._store.retrieve(question, k=self.top_k)
        context = "\n---\n".join(self._store.get_text(nid) for nid, _ in hits)
        with stage_tag("generator"):
            answer = self.llm.call(
                GEN_PROMPT.format(context=context, question=question),
                max_tokens=512,
                temperature=0.0,
            )
        return {
            "answer": answer,
            "abstained": False,
            "retrieved_ids": [nid for nid, _ in hits],
        }
