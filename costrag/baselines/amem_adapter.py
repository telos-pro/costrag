"""A-MEM method adapter for the 3-way comparison.

Wraps the vendored ``AgenticMemorySystem`` (``_amem_vendored.py``) and:

* routes every A-MEM LLM call (metadata extraction + memory evolution)
  through CostRAG's instrumented ``LLMClient`` so its cost lands in the
  shared ``TokenLog`` — fair, comparable absolute $;
* adds the retrieve -> build-context -> generate answer step that A-MEM
  itself does not provide, using the SAME generator prompt as the naive
  RAG baseline.
"""

from __future__ import annotations

from costrag.backends.base import LLMClient
from costrag.baselines._amem_vendored import AgenticMemorySystem, BaseLLMController
from costrag.baselines.rag import answer_prompt
from costrag.data.types import Conversation
from costrag.instrumentation.stage_tag import query_context, stage_tag


class _InstrumentedAMemController(BaseLLMController):
    """A-MEM ``BaseLLMController`` that delegates to CostRAG's ``LLMClient``.

    Every A-MEM completion is therefore logged to the shared ``TokenLog``
    under the ``metadata`` stage (A-MEM's calls are all metadata
    extraction / memory evolution).
    """

    def __init__(self, llm: LLMClient) -> None:
        self.llm = llm

    def get_completion(
        self, prompt: str, response_format: dict | None = None, temperature: float = 0.7
    ) -> str:
        # A-MEM always asks for structured (json_schema) output; map that to
        # our client's json_mode so the model returns a JSON object.
        with stage_tag("metadata"):
            return self.llm.call(
                prompt,
                json_mode=bool(response_format),
                temperature=temperature,
                max_tokens=1000,
            )


class AMem:
    """Adapter over A-MEM's ``AgenticMemorySystem``.

    One instance handles one conversation: :meth:`ingest` then
    :meth:`answer` per question.
    """

    name = "amem"

    def __init__(
        self, llm: LLMClient, *, top_k: int = 10, model_name: str = "all-MiniLM-L6-v2"
    ) -> None:
        self.llm = llm
        self.top_k = top_k
        self.model_name = model_name
        self._sys: AgenticMemorySystem | None = None

    def ingest(self, conv: Conversation, turn_limit: int | None = None) -> None:
        """Ingest turns via A-MEM ``add_note`` (metadata + evolution per turn)."""
        # Inject the instrumented controller so no LLM call bypasses the log.
        self._sys = AgenticMemorySystem(
            model_name=self.model_name,
            controller=_InstrumentedAMemController(self.llm),
        )
        turns = conv.turns[:turn_limit] if turn_limit is not None else conv.turns
        n = len(turns)
        for i, turn in enumerate(turns):
            # Strictly increasing per-turn timestamp — same formula as the
            # baseline / ours runners, so Temporal-category questions are
            # treated equally across methods.
            with query_context("__ingest__"):
                self._sys.add_note(
                    turn.memory_text(),
                    time=str(float(turn.session_id) + i / max(n, 1)),
                )

    def answer(
        self, question: str, qa_id: str, choices: list[str] | None = None
    ) -> dict:
        """Retrieve related memories, build a context block, generate one answer.

        ``choices`` (LoCoMo category-5): forces the 2-choice answer protocol.
        """
        if self._sys is None:
            raise RuntimeError("AMem.answer called before ingest()")
        with stage_tag("retrieval"):
            memory_str, indices = self._sys.find_related_memories(
                question, k=self.top_k
            )
        context = memory_str or ""
        with stage_tag("generator"):
            answer = self.llm.call(
                answer_prompt(question, context, choices),
                max_tokens=512,
                temperature=0.0,
            )
        return {
            "answer": answer,
            "abstained": False,
            "retrieved_ids": [str(int(i)) for i in indices],
        }
