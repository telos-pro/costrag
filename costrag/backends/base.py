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

Subclasses additionally provide convenience methods:

* ``judge_links(text, candidates)`` — link relation judgment (ADM)
* ``generate(query, context)`` — final answer generation
* ``choose_action(state)`` — planner action selection (optional)

Concrete implementations are in ``openai_client.py`` etc. A mock
implementation suitable for tests is in this same module.
"""

from __future__ import annotations

import abc
import json
import re
import time
import warnings
from dataclasses import dataclass
from typing import Optional

from costrag.backends.pricing import PRICING
from costrag.backends.tier import ModelTier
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
        # Number of times ``judge_links`` hit the JSON-parse fallback.
        # A non-zero value means some link judgments degraded to
        # all-"unrelated" and were NOT genuine results — surfaced here so
        # malformed responses are observable rather than silent.
        self.judge_links_parse_failures = 0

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
        # PRICING always stores a ModelTier enum; assert it rather than
        # defensively coercing arbitrary types (the old hasattr branch
        # was dead code).
        assert isinstance(tier, ModelTier), (
            f"PRICING[{self.model!r}]['tier'] must be a ModelTier, got {tier!r}"
        )
        rec = CallRecord(
            timestamp=time.time(),
            query_id=current_query_id() or "untagged",
            stage=current_stage_tag() or "untagged",
            model=self.model,
            tier=tier.value,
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
        completion = self.call(prompt, max_tokens=256, json_mode=True)
        # Strip markdown fences and extract the first {...} block — some
        # models (e.g. kimi-k2-6) wrap the JSON in ```json ... ``` even
        # when json_mode is active.
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", completion.strip(), flags=re.MULTILINE).strip()
        if not raw.startswith("{"):
            i = raw.find("{")
            if i != -1:
                raw = raw[i:]
        if not raw.endswith("}"):
            j = raw.rfind("}")
            if j != -1:
                raw = raw[: j + 1]
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            # Defensive fallback: mark all unrelated. This is
            # indistinguishable from a genuine all-"unrelated" result, so
            # record and warn that a parse failure occurred — callers /
            # experiments can inspect ``judge_links_parse_failures``.
            self.judge_links_parse_failures += 1
            warnings.warn(
                f"judge_links: malformed JSON from model {self.model!r}; "
                f"falling back to all-'unrelated' "
                f"(parse_failures={self.judge_links_parse_failures})",
                RuntimeWarning,
                stacklevel=2,
            )
            return {str(i): "unrelated" for i in range(len(candidate_texts))}

    # The following are stubs — concrete subclasses or experiment-
    # specific subclasses provide implementations.

    def choose_action(self, state: dict) -> str:
        """Planner action selection. Returns one of the Action enum values."""
        raise NotImplementedError(
            "choose_action must be implemented by a planner-capable subclass"
        )

    def generate(self, query: str, context: str, choices: list[str] | None = None) -> str:
        """Final answer generation.

        Prompt kept byte-identical to ``baselines.rag.GEN_PROMPT`` so "ours"
        and every baseline answer under the same instruction — a fair
        comparison.

        ``choices``: when given, the answer is a forced selection rather than
        open-ended generation. A 2-option list uses the LoCoMo category-5
        protocol (``costrag.eval.cat5``, kept byte-identical); an N-option list
        uses the generic multiple-choice prompt (``costrag.eval.mcq``) — this
        is the QuALITY (4-choice) path.
        """
        if choices:
            if len(choices) == 2:
                from costrag.eval.cat5 import format_choice_prompt

                prompt = format_choice_prompt(query, context, choices)
            else:
                from costrag.eval.mcq import format_mcq_prompt

                prompt = format_mcq_prompt(query, context, choices)
        else:
            prompt = (
                f"Answer the question using only the context below.\n"
                f"Reply with a direct, concise answer — ideally a few words, at "
                f"most one short sentence. State the relevant fact plainly; do "
                f"not hedge, explain, or refuse when the context supports an "
                f"answer. Questions may be phrased with a misleading premise — "
                f"still answer with what the context actually says. Only reply "
                f'"Not mentioned" if the context contains nothing relevant to '
                f"the question.\n\n"
                f"CONTEXT:\n{context}\n\nQUESTION: {query}\n\nANSWER:"
            )
        # Greedy decoding for the answer: QA evaluation must be
        # reproducible and comparable across methods/runs.
        return self.call(prompt, max_tokens=512, temperature=0.0)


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

    def choose_action(self, state: dict) -> str:
        return "read_breadth"
