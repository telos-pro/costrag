"""Plain RAG baselines — retrieve then generate once, no controller.

Two methods, distinguished only by their retriever:

* :class:`DenseRAG` (``naive-rag``) — pure semantic (embedding cosine)
  top-k retrieval. The genuine *naive* baseline: no keyword channel, no
  controller, no memory metadata.
* :class:`HybridRAG` (``hybrid-rag``) — CostRAG's two-channel
  semantic+keyword min-fusion retriever (``MemoryStore.retrieve``)
  without the CostRAG controller / SGT gate / ADM. This is effectively the
  **controller ablation of "ours"**: it isolates how much the test-time
  controller adds on top of CostRAG's own retriever.

Both ingest embed-only (zero LLM calls) and issue exactly one generation
call per query, with an identical prompt — a fair comparison.
"""

from __future__ import annotations

from costrag.backends.base import LLMClient
from costrag.backends.embedder import Embedder
from costrag.data.types import Conversation
from costrag.index.memory import MemoryStore
from costrag.index.retriever import cosine
from costrag.instrumentation.stage_tag import stage_tag

# Shared by every plain-RAG baseline and the A-mem adapter so all of them
# generate the answer with an identical prompt — a fair comparison. Kept
# byte-identical to ``LLMClient.generate``'s prompt (costrag/backends/base.py)
# so "ours" and the baselines answer under the same instruction.
GEN_PROMPT = (
    "Answer the question using only the context below.\n"
    "Reply with a direct, concise answer — ideally a few words, at most one "
    "short sentence. State the relevant fact plainly; do not hedge, explain, "
    "or refuse when the context supports an answer. Questions may be phrased "
    "with a misleading premise — still answer with what the context actually "
    "says. Only reply \"Not mentioned\" if the context contains nothing "
    "relevant to the question.\n\n"
    "CONTEXT:\n{context}\n\nQUESTION: {question}\n\nANSWER:"
)


class _RAGBase:
    """Shared ingest + generate; subclasses define :meth:`_retrieve`.

    One instance handles one conversation: :meth:`ingest` then
    :meth:`answer` per question.
    """

    name = "rag"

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

    def _retrieve(self, question: str) -> list[str]:
        """Return the ids of the top-k retrieved notes."""
        raise NotImplementedError

    def answer(self, question: str, qa_id: str) -> dict:
        """Retrieve top-k, build a context block, generate one answer."""
        if self._store is None:
            raise RuntimeError(f"{type(self).__name__}.answer called before ingest()")
        with stage_tag("retrieval"):
            ids = self._retrieve(question)
        context = "\n---\n".join(self._store.get_text(nid) for nid in ids)
        with stage_tag("generator"):
            answer = self.llm.call(
                GEN_PROMPT.format(context=context, question=question),
                max_tokens=512,
                temperature=0.0,
            )
        return {"answer": answer, "abstained": False, "retrieved_ids": ids}


class DenseRAG(_RAGBase):
    """Naive RAG: pure semantic (embedding cosine) top-k retrieval.

    The genuine naive baseline — no keyword/BM25 channel, no controller.
    """

    name = "naive-rag"

    def _retrieve(self, question: str) -> list[str]:
        q_vec = self.embedder.embed_one(question)
        scored = [
            (nid, cosine(q_vec, note.embedding))
            for nid, note in self._store.notes.items()
        ]
        scored.sort(key=lambda x: x[1], reverse=True)
        return [nid for nid, _ in scored[: self.top_k]]


class HybridRAG(_RAGBase):
    """CostRAG's two-channel (semantic + keyword) min-fusion retriever
    without the CostRAG controller — the controller-ablation of "ours"."""

    name = "hybrid-rag"

    def _retrieve(self, question: str) -> list[str]:
        hits = self._store.retrieve(question, k=self.top_k)
        return [nid for nid, _ in hits]
