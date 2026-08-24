"""MemGPT baseline adapter for the method comparison.

Minimal faithful reimplementation of MemGPT's core mechanism — *paged
virtual context*: a bounded in-context working set plus an unbounded
**archival memory** the LLM searches on demand. The reference
implementation (``references/MemGPT``) pins incompatible legacy deps
(``llama-index`` 0.8, ``openai`` 0.27, ``faiss``) and cannot be vendored
verbatim; this module reproduces the essential loop in CostRAG style.

Faithful to MemGPT:

* archival memory is an embedding index over every stored turn;
* the LLM itself decides, at each step, whether to ``search`` archival
  memory again or to ``answer`` — MemGPT's defining "LLM-driven memory
  paging" via function calls.

Adapted for a fair comparison:

* MemGPT's OpenAI function-calling is emulated with the ``json_mode``
  text protocol CostRAG uses for every structured LLM decision — the
  ``LLMClient`` is a single-shot text/JSON interface by design (see
  ``backends/base.py``); MemGPT's own loop also just parses JSON args;
* the final answer is generated with the shared ``GEN_PROMPT`` so the
  comparison isolates the *memory mechanism*, not prompt engineering
  (identical choice to the A-MEM adapter).
"""

from __future__ import annotations

import json

from costrag.backends.base import LLMClient
from costrag.backends.embedder import Embedder
from costrag.baselines.rag import answer_prompt
from costrag.data.types import Conversation
from costrag.index.retriever import cosine
from costrag.instrumentation.stage_tag import stage_tag

# The LLM's per-step paging decision. Emulates MemGPT's function call:
# `archival_memory_search` vs. emitting the final answer.
_DECIDE_PROMPT = (
    "You are MemGPT, an agent answering a QUESTION from a paged memory.\n"
    "You may search an archival memory of past conversation turns.\n\n"
    "QUESTION: {question}\n\n"
    "EVIDENCE GATHERED SO FAR ({n} search(es) done):\n{evidence}\n\n"
    "Decide the next step. Respond with ONE JSON object:\n"
    '- to search archival memory: {{"action": "search", "query": "<terms>"}}\n'
    '- to answer now (evidence sufficient, or more search unlikely to '
    'help): {{"action": "answer"}}'
)


class MemGPT:
    """MemGPT memory baseline. One instance handles one conversation:
    :meth:`ingest` then :meth:`answer` per question."""

    name = "memgpt"

    def __init__(
        self,
        llm: LLMClient,
        embedder: Embedder,
        *,
        top_k: int = 10,
        max_steps: int = 3,
    ) -> None:
        self.llm = llm
        self.embedder = embedder
        self.top_k = top_k
        self.max_steps = max_steps
        # Archival memory: list of (note_id, text, embedding).
        self._archive: list[tuple[str, str, list[float]]] = []

    def ingest(self, conv: Conversation, turn_limit: int | None = None) -> None:
        """Embed every turn into archival memory. Embed-only — no LLM calls
        (MemGPT's archival insert is mechanical)."""
        turns = conv.turns[:turn_limit] if turn_limit is not None else conv.turns
        self._archive = []
        for i, turn in enumerate(turns):
            text = turn.memory_text()
            self._archive.append(
                (f"{conv.conv_id}_t{i}", text, self.embedder.embed_one(text))
            )

    def _search(self, query: str) -> list[tuple[str, str]]:
        """Embedding top-k over archival memory. Returns (note_id, text)."""
        q_vec = self.embedder.embed_one(query)
        scored = [
            (nid, text, cosine(q_vec, emb)) for nid, text, emb in self._archive
        ]
        scored.sort(key=lambda x: x[2], reverse=True)
        return [(nid, text) for nid, text, _ in scored[: self.top_k]]

    @staticmethod
    def _parse_decision(raw: str) -> dict:
        """Parse the paging decision; default to 'answer' on any failure."""
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict) and obj.get("action") in ("search", "answer"):
                return obj
        except (json.JSONDecodeError, TypeError):
            pass
        return {"action": "answer"}

    def answer(
        self, question: str, qa_id: str, choices: list[str] | None = None
    ) -> dict:
        """Run the paged-memory loop, then generate one answer.

        ``choices`` (LoCoMo category-5): forces the 2-choice answer protocol.
        """
        if not self._archive:
            raise RuntimeError("MemGPT.answer called before ingest()")

        evidence: list[str] = []
        retrieved_ids: list[str] = []
        seen: set[str] = set()

        for step in range(self.max_steps):
            ev_text = "\n".join(evidence) if evidence else "(none yet)"
            with stage_tag("planner"):
                raw = self.llm.call(
                    _DECIDE_PROMPT.format(
                        question=question, n=step, evidence=ev_text
                    ),
                    json_mode=True,
                    max_tokens=128,
                    temperature=0.0,
                )
            decision = self._parse_decision(raw)
            if decision["action"] == "answer":
                break
            # action == "search": page in more archival memory
            query = decision.get("query") or question
            for nid, text in self._search(query):
                if nid not in seen:
                    seen.add(nid)
                    retrieved_ids.append(nid)
                    evidence.append(text)

        # Fallback: never answer on empty evidence (MemGPT would search).
        if not evidence:
            for nid, text in self._search(question):
                if nid not in seen:
                    seen.add(nid)
                    retrieved_ids.append(nid)
                    evidence.append(text)

        context = "\n---\n".join(evidence)
        with stage_tag("generator"):
            answer = self.llm.call(
                answer_prompt(question, context, choices),
                max_tokens=512,
                temperature=0.0,
            )
        return {"answer": answer, "abstained": False, "retrieved_ids": retrieved_ids}
