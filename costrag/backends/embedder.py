"""Embedding backends.

The default is a local SentenceTransformer (``all-MiniLM-L6-v2``) — the
same encoder A-MEM uses, so baseline reproduction is faithful and the
embedding step costs nothing. An OpenAI embedder is provided as an
alternative; because it is billed, it writes a ``CallRecord`` so its
cost appears in the same token log as LLM calls.
"""

from __future__ import annotations

import abc
import os
import time
from typing import Optional

from costrag.instrumentation.stage_tag import current_query_id, current_stage_tag
from costrag.instrumentation.token_log import CallRecord, TokenLog


class Embedder(abc.ABC):
    """Abstract batch embedder."""

    dim: int

    @abc.abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts. Returns one vector per input."""
        ...

    def embed_one(self, text: str) -> list[float]:
        return self.embed([text])[0]


class SentenceTransformerEmbedder(Embedder):
    """Local SentenceTransformer encoder (free; no API, no cost record)."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "sentence-transformers missing — `pip install sentence-transformers`"
            ) from exc
        self.model_name = model_name
        self._model = SentenceTransformer(model_name)
        # sentence-transformers renamed get_sentence_embedding_dimension ->
        # get_embedding_dimension; prefer the new name, fall back for old.
        get_dim = getattr(
            self._model,
            "get_embedding_dimension",
            self._model.get_sentence_embedding_dimension,
        )
        self.dim = int(get_dim())

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vecs = self._model.encode(texts, show_progress_bar=False, convert_to_numpy=True)
        return [v.tolist() for v in vecs]


class OpenAIEmbedder(Embedder):
    """OpenAI embeddings API. Billed — writes a cost record per batch."""

    def __init__(
        self,
        token_log: TokenLog,
        *,
        model: str = "openai-text-embedding-3-small",
        api_model: str = "text-embedding-3-small",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        dim: int = 1536,
    ) -> None:
        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover
            raise ImportError("OpenAI SDK missing — `pip install openai`") from exc
        key = api_key or os.getenv("OPENAI_API_KEY")
        if not key:
            raise ValueError("No API key — set OPENAI_API_KEY or pass api_key.")
        self.token_log = token_log
        self.model = model
        self.api_model = api_model
        self.dim = dim
        self._client = OpenAI(api_key=key, base_url=base_url)

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        t0 = time.time()
        # The text-embedding-3 models accept a ``dimensions`` param to
        # truncate the output vector; without it text-embedding-3-large
        # returns 3072-dim vectors that disagree with ``self.dim``. Older
        # models (ada-002) do not support the param, so guard on the name.
        req: dict = {"model": self.api_model, "input": texts}
        if "text-embedding-3" in self.api_model:
            req["dimensions"] = self.dim
        resp = self._client.embeddings.create(**req)
        if self.token_log is not None:
            self.token_log.append(
                CallRecord(
                    timestamp=time.time(),
                    query_id=current_query_id() or "untagged",
                    stage=current_stage_tag() or "embed",
                    model=self.model,
                    tier="budget",
                    tokens_in=resp.usage.prompt_tokens,
                    tokens_out=0,
                    latency_ms=(time.time() - t0) * 1000.0,
                    mechanism_tags=[],
                )
            )
        return [d.embedding for d in resp.data]
