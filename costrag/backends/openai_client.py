"""OpenAI-compatible instrumented LLM client.

Works against the OpenAI API and any OpenAI-compatible endpoint
(DeepSeek, OpenRouter, vLLM/SGLang) by setting ``base_url``. Every call
goes through the base ``LLMClient.call``, so cost logging is mandatory
and uniform — this same client is used to instrument the baseline
systems (A-MEM, MemGPT, MemoryBank) so their cost is comparable.

The PRICING-table key (``model``) and the provider's API model id
(``api_model``) are kept separate: e.g. ``model="deepseek-v3-2"`` for
pricing, ``api_model="deepseek-chat"`` for the request.
"""

from __future__ import annotations

import os
import time
from typing import Optional

from costrag.backends.base import LLMClient, Usage
from costrag.backends.pricing import PRICING
from costrag.backends.tier import ModelTier
from costrag.instrumentation.token_log import TokenLog


# Reasoning models reject ``max_tokens`` on Chat Completions and require
# ``max_completion_tokens`` instead. They are detected by (a) the pricing
# tier (FRONTIER_REASONING) or (b) the api_model name prefix, since
# OpenAI-compatible endpoints may route reasoning models not in PRICING.
_REASONING_NAME_PREFIXES = ("gpt-5", "o1", "o3", "o4")


def _is_reasoning_model(pricing_key: str, api_model: str) -> bool:
    """True if the model needs ``max_completion_tokens`` rather than ``max_tokens``."""
    entry = PRICING.get(pricing_key)
    if entry is not None and entry.get("tier") is ModelTier.FRONTIER_REASONING:
        return True
    name = api_model.lower()
    return any(name.startswith(p) for p in _REASONING_NAME_PREFIXES)


# Substrings that mark a transient API failure worth retrying. A long
# (~2k-query × 6-method) run otherwise dies on a single 503 / rate limit.
_TRANSIENT_MARKERS = (
    "timeout",
    "timed out",
    "connection",
    "proxyerror",
    "rate limit",
    "ratelimit",
    "429",
    "500",
    "502",
    "503",
    "504",
    "overloaded",
    "service unavailable",
    "temporarily unavailable",
    "apiconnectionerror",
)


def _is_transient(exc: Exception) -> bool:
    """Heuristic: is this exception a retryable transient API failure?"""
    text = f"{type(exc).__name__} {exc}".lower()
    return any(marker in text for marker in _TRANSIENT_MARKERS)


class OpenAIClient(LLMClient):
    """Instrumented chat-completions client for OpenAI-compatible APIs.

    Parameters
    ----------
    model              : Pricing-table key (must exist in ``PRICING``).
    token_log          : Active ``TokenLog``.
    api_model          : Provider model id sent in the request. Defaults
                         to ``model`` (correct for the ``gpt-*`` family).
    api_key            : API key; defaults to ``$OPENAI_API_KEY``.
    base_url           : OpenAI-compatible endpoint; ``None`` for OpenAI.
    default_max_tokens : Per-call output cap unless overridden.
    default_temperature: Sampling temperature unless overridden.
    max_retries        : Bounded retries on transient API failures
                         (timeouts, 5xx, rate limits) with exponential backoff.
    """

    def __init__(
        self,
        model: str,
        token_log: TokenLog,
        *,
        api_model: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        default_max_tokens: int = 1024,
        default_temperature: float = 0.7,
        max_retries: int = 5,
    ) -> None:
        super().__init__(model=model, token_log=token_log)
        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover
            raise ImportError("OpenAI SDK missing — `pip install openai`") from exc

        key = api_key or os.getenv("OPENAI_API_KEY")
        if not key:
            raise ValueError(
                "No API key — set OPENAI_API_KEY or pass api_key explicitly."
            )
        self.api_model = api_model or model
        self.default_max_tokens = default_max_tokens
        self.default_temperature = default_temperature
        self.max_retries = max_retries
        self._client = OpenAI(api_key=key, base_url=base_url)

    def _raw_call(self, prompt: str, **kwargs) -> tuple[str, Usage]:
        """Execute one chat-completion. Returns (text, real token usage).

        Recognised kwargs: ``max_tokens``, ``temperature``, ``system``,
        ``json_mode`` (bool). ``_mechanism_tags`` is consumed by the base
        ``call`` and ignored here.
        """
        system = kwargs.get("system", "You are a helpful, precise assistant.")
        max_tokens = kwargs.get("max_tokens", self.default_max_tokens)
        # Reasoning models (gpt-5 family, o-series) reject ``max_tokens`` and
        # require ``max_completion_tokens``; non-reasoning models keep
        # ``max_tokens``. Emit the correct param name for this model.
        token_param = (
            "max_completion_tokens"
            if _is_reasoning_model(self.model, self.api_model)
            else "max_tokens"
        )
        req: dict = {
            "model": self.api_model,
            token_param: max_tokens,
            "temperature": kwargs.get("temperature", self.default_temperature),
        }
        if kwargs.get("json_mode"):
            # OpenAI's JSON mode requires the word "json" in the messages.
            system = system + " Respond ONLY with a single valid JSON object."
            req["response_format"] = {"type": "json_object"}
        req["messages"] = [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ]

        resp = self._create_with_retry(req)
        text = resp.choices[0].message.content or ""
        usage = resp.usage
        return text, Usage(
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
        )

    def _create_with_retry(self, req: dict):
        """Issue the chat-completion request, retrying transient failures.

        Exponential backoff (1s, 2s, 4s, ...); non-transient errors and the
        final attempt's failure are re-raised so the caller still sees them.
        """
        attempt = 0
        while True:
            try:
                return self._client.chat.completions.create(**req)
            except Exception as exc:  # noqa: BLE001 - classified by _is_transient
                attempt += 1
                if attempt > self.max_retries or not _is_transient(exc):
                    raise
                time.sleep(2.0 ** (attempt - 1))
