"""Base LLM client with mandatory cost logging.

Every concrete LLM adapter (OpenAI, Anthropic, DeepSeek, local) MUST
subclass ``LLMClient`` and override ``_raw_call``. The base class's
``call`` method is final and handles:

1. Reading the active stage tag from the thread-local context manager.
2. Timing the call.
3. Computing token counts (input and output).
4. Writing a ``CallRecord`` to the bound ``TokenLog``.
5. Returning the response.

The two invariants enforced by this design:

* **No LLM call escapes cost logging.** It's impossible to bypass the
  logger without explicitly subclassing around ``call``.
* **Every call carries a stage tag.** If none is active, the tag is
  ``"untagged"`` — but this should never happen in production code.

Subclasses additionally implement convenience methods used by ADM:

* ``generate_questions(text, n)`` — hypothetical question generation
* ``embed_batch(texts)`` — batch embedding
* ``judge_links(text, candidates)`` — link relation judgment
* ``choose_action(state)`` — planner action selection
* ``generate(query, context)`` — final answer generation

Concrete implementations are in ``openai_client.py``, ``deepseek_client.py``,
etc. A mock implementation suitable for tests is in this same module.
"""

from __future__ import annotations

import abc
import json
import time
from dataclasses import dataclass
from typing import Optional

from costrag.backends.pricing import PRICING
from costrag.instrumentation.stage_tag import current_stage_tag, current_query_id
from costrag.instrumentation.token_log import CallRecord, TokenLog


# ---------------------------------------------------------------------------
# Usage object returned by ``_raw_call``
# ---------------------------------------------------------------------------


@dataclass
class Usage:
    """Token counts reported by the underlying API."""

    prompt_tokens: int
    completion_tokens: int


# ---------------------------------------------------------------------------
# Base client
# ---------------------------------------------------------------------------


class LLMClient(abc.ABC):
    """Abstract base for all LLM clients in CostRAG.

    Parameters
    ----------
    model      : Model identifier (must exist in ``PRICING``).
    token_log  : Active ``TokenLog`` instance. All calls write to this.
    """

    def __init__(self, model: str, token_log: TokenLog) -> None:
        if model not in PRICING:
            raise KeyError(
                f"Model {model!r} not in pricing table. Add it to "
                f"costrag.backends.pricing.PRICING before use."
            )
        self.model = model
        self.token_log = token_log

    # ------------------------------------------------------------------
    # The final ``call`` method — do NOT override
    # ------------------------------------------------------------------

    def call(self, prompt: str, **kwargs) -> str:
        """Execute an LLM call with mandatory cost logging.

        Returns
        -------
        str
            The text completion. Token usage is logged side-channel.
        """
        t0 = time.time()
        response, usage = self._raw_call(prompt, **kwargs)
        latency_ms = (time.time() - t0) * 1000.0

        tier = PRICING[self.model]["tier"]
        rec = CallRecord(
            timestamp=time.time(),
            query_id=current_query_id() or "untagged",
            stage=current_stage_tag() or "untagged",
            model=self.model,
            tier=tier.value if hasattr(tier, "value") else str(tier),
            tokens_in=usage.prompt_tokens,
            tokens_out=usage.completion_tokens,
            latency_ms=latency_ms,
            mechanism_tags=kwargs.get("_mechanism_tags", []),
        )
        self.token_log.append(rec)
        return response

    # ------------------------------------------------------------------
    # Abstract: concrete subclasses must implement
    # ------------------------------------------------------------------

    @abc.abstractmethod
    def _raw_call(self, prompt: str, **kwargs) -> tuple[str, Usage]:
        """Execute the raw API call. Return (text, usage)."""
        ...

    # ------------------------------------------------------------------
    # Convenience methods — concrete by default, override for efficiency
    # ------------------------------------------------------------------

    def generate_questions(self, text: str, n: int = 5) -> list[str]:
        """Generate ``n`` hypothetical questions for a node's text.

        Used by ADM tree-node materialization. Default implementation
        uses a simple prompt; subclasses may override.
        """
        prompt = (
            f"Generate {n} diverse questions that the following passage "
            f"can answer. One question per line, no numbering.\n\n"
            f"PASSAGE:\n{text}\n\nQUESTIONS:"
        )
        completion = self.call(prompt, max_tokens=256)
        lines = [l.strip("- •.").strip() for l in completion.split("\n") if l.strip()]
        return lines[:n]

    def judge_links(
        self,
        text: str,
        candidate_texts: list[str],
    ) -> dict[str, str]:
        """Judge link relations between ``text`` and each candidate.

        Returns a dict from candidate index (as string) to relation
        type. Default implementation requests a JSON response.
        """
        cands = "\n".join(f"[{i}] {c}" for i, c in enumerate(candidate_texts))
        prompt = (
            "For each candidate, classify its relation to the source "
            "into one of: {elaborates, contradicts, refines, references, "
            "unrelated}. Respond in JSON: {\"0\": \"...\", \"1\": \"...\", ...}\n\n"
            f"SOURCE:\n{text}\n\nCANDIDATES:\n{cands}\n\nJSON:"
        )
        completion = self.call(prompt, max_tokens=256)
        try:
            return json.loads(completion)
        except json.JSONDecodeError:
            # Defensive fallback: mark all unrelated
            return {str(i): "unrelated" for i in range(len(candidate_texts))}

    # The following are stubs — concrete subclasses or experiment-
    # specific subclasses provide implementations.

    def choose_action(self, state: dict) -> str:
        """Planner action selection. Returns one of the Action enum values."""
        raise NotImplementedError(
            "choose_action must be implemented by a planner-capable subclass"
        )

    def generate(self, query: str, context: str) -> str:
        """Final answer generation. Default implementation is straightforward."""
        prompt = (
            f"Answer the question using only the context. Be concise.\n\n"
            f"CONTEXT:\n{context}\n\nQUESTION: {query}\n\nANSWER:"
        )
        return self.call(prompt, max_tokens=512)

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Batch embedding. Subclasses must override if they support it."""
        raise NotImplementedError(
            "embed_batch must be implemented (use a dedicated embedder client)"
        )


# ---------------------------------------------------------------------------
# Mock client (for tests)
# ---------------------------------------------------------------------------


class MockLLMClient(LLMClient):
    """Deterministic mock for unit and smoke tests.

    Returns canned responses based on prompt prefixes:
    * Questions prompt → fixed list of n placeholder questions
    * Links prompt → all "unrelated"
    * Action prompt → "read_breadth"
    * Generate prompt → "mock_answer"
    """

    def __init__(self, token_log: TokenLog) -> None:
        super().__init__(model="mock", token_log=token_log)

    def _raw_call(self, prompt: str, **kwargs) -> tuple[str, Usage]:
        # Token counts are simulated as len // 4 (rough byte-pair estimate)
        tin = max(1, len(prompt) // 4)
        if "questions" in prompt.lower():
            n = 5
            response = "\n".join(f"What is item {i}?" for i in range(n))
        elif "relation" in prompt.lower():
            response = '{"0": "unrelated"}'
        elif "context" in prompt.lower() and "question" in prompt.lower():
            response = "mock_answer"
        else:
            response = "mock_response"
        tout = max(1, len(response) // 4)
        return response, Usage(prompt_tokens=tin, completion_tokens=tout)

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        # Deterministic pseudo-embeddings for tests
        return [[float(len(t) % 13), float(len(t) % 7), 0.1] for t in texts]

    def choose_action(self, state: dict) -> str:
        return "read_breadth"
