"""Shared two-channel retrieval scoring.

With the answerability channel dropped (DESIGN v0.2), both retrieval
channels — semantic (dense cosine) and keyword (BM25) — are LLM-free.
There is therefore *no expensive stage to gate*: both channels are
computed directly over the full candidate set, then combined by
weakest-link min-fusion. The cascade / ``shortlist_n`` of earlier drafts
was motivated only by the (now removed) expensive answerability channel;
``Index.retrieve`` keeps the ``shortlist_n`` parameter for interface
stability, but it is a no-op at the corpus sizes in this paper (one
conversation, or one document's RAPTOR tree).

This module is shared by ``MemoryStore`` (flat note store) and
``TreeIndex`` (RAPTOR collapsed tree): both build a list of
``Candidate`` and call :func:`two_channel_retrieve`.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from costrag.core.score import min_fusion, normalize_per_query
from costrag.core.types import ChannelScore


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenization (the keyword channel's tokens)."""
    return re.findall(r"[a-z0-9]+", text.lower())


def cosine(a: list[float], b: list[float]) -> float:
    """Cosine similarity of two dense vectors."""
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


@dataclass
class Candidate:
    """A scorable retrieval unit and its precomputed features.

    ``embedding`` is the dense vector; ``kw_tokens`` are the tokens that
    feed the BM25 keyword channel (typically ``tokenize(text + keywords)``).
    """

    node_id: str
    embedding: list[float]
    kw_tokens: list[str]


def two_channel_retrieve(
    q_embed: list[float],
    q_tokens: list[str],
    candidates: list[Candidate],
    k: int,
) -> list[tuple[str, ChannelScore]]:
    """Score every candidate on both channels, min-fuse, return top-k.

    Both channels are computed over the *entire* candidate set — there is
    no semantic prefilter, so a keyword-only-relevant candidate is not
    silently dropped.

    Returns
    -------
    list[(node_id, ChannelScore)]
        Top-k pairs sorted by min-fusion descending. The ``ChannelScore``
        values are per-query min-max normalized.
    """
    if not candidates:
        return []

    sem = [cosine(q_embed, c.embedding) for c in candidates]
    kw = _bm25_scores(q_tokens, [c.kw_tokens for c in candidates])

    raw = [
        ChannelScore(s_sem=sem[i], s_kw=kw[i], s_ans=None)
        for i in range(len(candidates))
    ]
    norm = normalize_per_query(raw)
    ranked = sorted(
        zip((c.node_id for c in candidates), norm),
        key=lambda pair: min_fusion(pair[1]),
        reverse=True,
    )
    return ranked[:k]


def _bm25_scores(q_tokens: list[str], corpus_tokens: list[list[str]]) -> list[float]:
    """BM25 score of the query against each tokenized document."""
    from rank_bm25 import BM25Okapi

    if not corpus_tokens:
        return []
    # BM25Okapi requires every document to be non-empty.
    safe = [toks if toks else ["<empty>"] for toks in corpus_tokens]
    bm25 = BM25Okapi(safe)
    return [float(s) for s in bm25.get_scores(q_tokens)]
