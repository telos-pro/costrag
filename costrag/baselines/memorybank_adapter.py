"""MemoryBank baseline adapter for the method comparison.

Minimal faithful reimplementation of MemoryBank's core mechanism —
**hierarchical summarized memory**: raw conversation turns plus
LLM-generated per-session summaries and a global summary, all retrievable
by embedding similarity. The reference implementation
(``references/MemoryBank-SiliconFriend``) pins incompatible legacy deps
(``langchain==0.0.146``, ``llama-index`` 0.5) and cannot be vendored
verbatim; this module reproduces the essential structure in CostRAG style.

Faithful to MemoryBank:

* memory is stored at two granularities — raw turns and distilled
  per-session summaries — plus a global summary (MemoryBank's
  ``overall_history``);
* retrieval is embedding top-k over that combined memory.

Adapted for a fair comparison:

* the Ebbinghaus **forgetting curve** is omitted — MemoryBank ships it
  off by default (``enable_forget_mechanism=False``) and it needs
  per-recall reinforcement history that a one-shot QA evaluation never
  produces;
* the final answer is generated with the shared ``GEN_PROMPT``, so the
  comparison isolates the *memory mechanism* (identical choice to the
  A-MEM and MemGPT adapters);
* summary LLM calls are tagged under ``__ingest__`` so write-side cost is
  attributed uniformly across methods.
"""

from __future__ import annotations

from costrag.backends.base import LLMClient
from costrag.backends.embedder import Embedder
from costrag.baselines.rag import answer_prompt
from costrag.data.types import Conversation
from costrag.index.retriever import cosine
from costrag.instrumentation.stage_tag import query_context, stage_tag

_SESSION_SUMMARY_PROMPT = (
    "Summarize the key facts, events, decisions, and statements in the "
    "following conversation session. Be comprehensive but concise.\n\n"
    "SESSION:\n{text}\n\nSUMMARY:"
)
_GLOBAL_SUMMARY_PROMPT = (
    "Summarize the overall history and the recurring themes across these "
    "per-session summaries.\n\n"
    "SESSION SUMMARIES:\n{text}\n\nOVERALL SUMMARY:"
)


class MemoryBank:
    """MemoryBank memory baseline. One instance handles one conversation:
    :meth:`ingest` then :meth:`answer` per question."""

    name = "memorybank"

    def __init__(
        self,
        llm: LLMClient,
        embedder: Embedder,
        *,
        top_k: int = 10,
    ) -> None:
        self.llm = llm
        self.embedder = embedder
        self.top_k = top_k
        # Combined memory index: list of (note_id, text, embedding).
        self._memory: list[tuple[str, str, list[float]]] = []

    def _add(self, note_id: str, text: str) -> None:
        if text:
            self._memory.append((note_id, text, self.embedder.embed_one(text)))

    def ingest(self, conv: Conversation, turn_limit: int | None = None) -> None:
        """Store raw turns, build per-session + global LLM summaries, and
        embed all of them into one retrieval index."""
        turns = conv.turns[:turn_limit] if turn_limit is not None else conv.turns
        self._memory = []

        # Group turns by session, preserving order.
        sessions: dict[int, list] = {}
        for turn in turns:
            sessions.setdefault(turn.session_id, []).append(turn)

        session_summaries: list[str] = []
        for sid, s_turns in sessions.items():
            # Raw-turn memory.
            for i, turn in enumerate(s_turns):
                self._add(f"{conv.conv_id}_s{sid}_t{i}", turn.memory_text())
            # Distilled per-session summary (one LLM call per session).
            transcript = "\n".join(t.memory_text() for t in s_turns)
            with query_context("__ingest__"), stage_tag("metadata"):
                summary = self.llm.call(
                    _SESSION_SUMMARY_PROMPT.format(text=transcript),
                    max_tokens=400,
                    temperature=0.0,
                )
            session_summaries.append(summary)
            self._add(f"{conv.conv_id}_s{sid}_summary", summary)

        # Global summary (MemoryBank's overall_history).
        if session_summaries:
            with query_context("__ingest__"), stage_tag("metadata"):
                global_summary = self.llm.call(
                    _GLOBAL_SUMMARY_PROMPT.format(
                        text="\n\n".join(session_summaries)
                    ),
                    max_tokens=400,
                    temperature=0.0,
                )
            self._add(f"{conv.conv_id}_global_summary", global_summary)

    def answer(
        self, question: str, qa_id: str, choices: list[str] | None = None
    ) -> dict:
        """Retrieve top-k from the combined memory, generate one answer.

        ``choices`` (LoCoMo category-5): forces the 2-choice answer protocol.
        """
        if not self._memory:
            raise RuntimeError("MemoryBank.answer called before ingest()")
        with stage_tag("retrieval"):
            q_vec = self.embedder.embed_one(question)
            scored = [
                (nid, text, cosine(q_vec, emb))
                for nid, text, emb in self._memory
            ]
            scored.sort(key=lambda x: x[2], reverse=True)
            top = scored[: self.top_k]
        context = "\n---\n".join(text for _, text, _ in top)
        with stage_tag("generator"):
            answer = self.llm.call(
                answer_prompt(question, context, choices),
                max_tokens=512,
                temperature=0.0,
            )
        return {
            "answer": answer,
            "abstained": False,
            "retrieved_ids": [nid for nid, _, _ in top],
        }
