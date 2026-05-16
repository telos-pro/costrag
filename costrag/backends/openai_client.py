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
from typing import Optional

from costrag.backends.base import LLMClient, Usage
from costrag.instrumentation.token_log import TokenLog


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
        self._client = OpenAI(api_key=key, base_url=base_url)

    def _raw_call(self, prompt: str, **kwargs) -> tuple[str, Usage]:
        """Execute one chat-completion. Returns (text, real token usage).

        Recognised kwargs: ``max_tokens``, ``temperature``, ``system``,
        ``json_mode`` (bool). ``_mechanism_tags`` is consumed by the base
        ``call`` and ignored here.
        """
        system = kwargs.get("system", "You are a helpful, precise assistant.")
        req: dict = {
            "model": self.api_model,
            "max_tokens": kwargs.get("max_tokens", self.default_max_tokens),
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

        resp = self._client.chat.completions.create(**req)
        text = resp.choices[0].message.content or ""
        usage = resp.usage
        return text, Usage(
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
        )
