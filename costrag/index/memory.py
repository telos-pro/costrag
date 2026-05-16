"""A-MEM-style memory store — ported from ``references/A-mem``.

This is CostRAG's long-conversation index. It keeps A-MEM's note model
and LLM metadata extraction, but differs deliberately (see DESIGN.md):

* **No memory evolution** (design fix A1). The write path is metadata
  extraction + embedding only; neighbouring notes are never mutated.
* **Lazy link judgment** (ADM). The link-relation judge is never run at
  write time — only the cheap cosine link-*candidates* are stored. The
  judge runs on first ``READ_DEPTH`` access, via the scheduler.
* **Two-channel retrieval** — ``min(s_sem, s_kw)``; no answerability
  channel (DESIGN v0.2).
* Every LLM call goes through the instrumented ``LLMClient``.
"""

from __future__ import annotations

import json
import re
import uuid
from typing import Optional

from costrag.backends.base import LLMClient
from costrag.backends.embedder import Embedder
from costrag.core.lifecycle import MaterializationScheduler
from costrag.core.types import ChannelScore, MemoryNote, NodeState
from costrag.index.base import Index
from costrag.index.retriever import Candidate, cosine, tokenize, two_channel_retrieve
from costrag.instrumentation.stage_tag import stage_tag

# ---------------------------------------------------------------------------
# Prompts and helpers
# ---------------------------------------------------------------------------

_METADATA_PROMPT = """Analyze the content below and return ONLY a JSON object:
{
  "keywords": ["at least 3 salient keywords - nouns, verbs, key concepts; exclude speaker names and bare times"],
  "context": "one sentence summarising the main topic and key points",
  "tags": ["at least 3 broad classification tags"]
}

Content:
"""


def _parse_json(raw: str, default: dict) -> dict:
    """Best-effort JSON extraction from an LLM response."""
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.MULTILINE).strip()
    if not s.startswith("{"):
        i = s.find("{")
        if i != -1:
            s = s[i:]
    if not s.endswith("}"):
        j = s.rfind("}")
        if j != -1:
            s = s[: j + 1]
    try:
        out = json.loads(s)
        return out if isinstance(out, dict) else dict(default)
    except (json.JSONDecodeError, ValueError):
        return dict(default)


# ---------------------------------------------------------------------------
# Memory store
# ---------------------------------------------------------------------------


class MemoryStore(Index):
    """Flat A-MEM-style note store with lazy (ADM) link materialization.

    Parameters
    ----------
    embedder        : Embedder for note and query vectors.
    llm             : LLM client for metadata extraction. If ``None``,
                      notes are stored without LLM metadata (keywords are
                      taken from a cheap tokenization instead).
    enable_metadata : When False, skip LLM metadata extraction entirely
                      (used by the C0 flat-dense baseline).
    link_top_m      : Number of cosine link candidates stored per note.
    """

    def __init__(
        self,
        embedder: Embedder,
        llm: Optional[LLMClient] = None,
        *,
        enable_metadata: bool = True,
        link_top_m: int = 10,
    ) -> None:
        self.notes: dict[str, MemoryNote] = {}
        self.embedder = embedder
        self.llm = llm
        self.enable_metadata = enable_metadata
        self.link_top_m = link_top_m
        self._order: list[str] = []  # insertion order — stable iteration

    # ------------------------------------------------------------------
    # Write path  (metadata + embed only — no link judge, no evolution)
    # ------------------------------------------------------------------

    def ingest(
        self,
        text: str,
        time: float = 0.0,
        note_id: Optional[str] = None,
        *,
        informative: bool = True,
    ) -> str:
        """Write one note. Never invokes the link judge (ADM)."""
        nid = note_id or str(uuid.uuid4())

        metadata: dict = {}
        if self.enable_metadata and self.llm is not None and informative:
            metadata = self._extract_metadata(text)

        keywords = list(metadata.get("keywords") or []) or tokenize(text)[:8]
        embedding = self.embedder.embed_one(self._embed_text(text, metadata))
        candidates = self._cosine_candidates(embedding)

        self.notes[nid] = MemoryNote(
            id=nid,
            text=text,
            time=time,
            embedding=embedding,
            keywords=keywords,
            metadata=metadata,
            state=NodeState.LIGHTWEIGHT,
            candidates=candidates,
            links=None,
        )
        self._order.append(nid)
        return nid

    def _extract_metadata(self, text: str) -> dict:
        default = {"keywords": [], "context": "", "tags": []}
        with stage_tag("metadata"):
            raw = self.llm.call(_METADATA_PROMPT + text, json_mode=True, max_tokens=400)
        return _parse_json(raw, default)

    @staticmethod
    def _embed_text(text: str, metadata: dict) -> str:
        """Document string fed to the encoder — text plus metadata, as A-MEM does."""
        parts = [text]
        if metadata.get("context"):
            parts.append(str(metadata["context"]))
        if metadata.get("keywords"):
            parts.append(", ".join(metadata["keywords"]))
        if metadata.get("tags"):
            parts.append(", ".join(metadata["tags"]))
        return " | ".join(parts)

    def _cosine_candidates(self, embedding: list[float]) -> list[str]:
        """Cheap cosine top-m link candidates among existing notes (no LLM)."""
        scored = [
            (nid, cosine(embedding, self.notes[nid].embedding)) for nid in self._order
        ]
        scored.sort(key=lambda x: x[1], reverse=True)
        return [nid for nid, _ in scored[: self.link_top_m]]

    # ------------------------------------------------------------------
    # Read path  (two-channel min-fusion retrieval)
    # ------------------------------------------------------------------

    def retrieve(
        self,
        query: str,
        k: int = 10,
        shortlist_n: int = 100,
        exclude: Optional[set[str]] = None,
        scheduler: Optional[MaterializationScheduler] = None,
    ) -> list[tuple[str, ChannelScore]]:
        """Two-channel ``min(s_sem, s_kw)`` retrieval.

        ``shortlist_n`` is accepted for interface stability but unused
        (both channels are LLM-free; see ``index/retriever.py``).
        ``scheduler`` is likewise unused: with the answerability channel
        dropped there is no query-time materialization — ADM acts only on
        ``READ_DEPTH`` (see ``follow_links``).
        """
        exclude = exclude or set()
        ids = [nid for nid in self._order if nid not in exclude]
        if not ids:
            return []
        q_embed = self.embedder.embed_one(query)
        candidates = [
            Candidate(
                node_id=nid,
                embedding=self.notes[nid].embedding,
                kw_tokens=tokenize(
                    self.notes[nid].text + " " + " ".join(self.notes[nid].keywords)
                ),
            )
            for nid in ids
        ]
        return two_channel_retrieve(q_embed, tokenize(query), candidates, k)

    # ------------------------------------------------------------------
    # Index interface
    # ------------------------------------------------------------------

    def get_text(self, node_id: str) -> str:
        return self.notes[node_id].text

    def follow_links(
        self,
        node_ids: list[str],
        scheduler: Optional[MaterializationScheduler] = None,
    ) -> dict[str, list[str]]:
        """``READ_DEPTH`` expansion — triggers lazy link materialization (ADM)."""
        out: dict[str, list[str]] = {}
        for nid in node_ids:
            note = self.notes[nid]
            if scheduler is not None and note.links is None:
                scheduler.on_read_depth(note, candidate_text_lookup=self.get_text)
            out[nid] = list((note.links or {}).keys())
        return out

    # ------------------------------------------------------------------
    # Misc
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.notes)
