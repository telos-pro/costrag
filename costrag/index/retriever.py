"""Shared two-channel retrieval scoring.

With the answerability channel dropped (DESIGN v0.2), both retrieval
channels — semantic (dense cosine) and keyword (BM25) — are LLM-free.
There is therefore *no expensive stage to gate*: both channels are
computed directly over the full candidate set, then merged by
Peak-Ratio Reciprocal Rank Fusion (``core.score.pr_rrf``). The cascade /
``shortlist_n`` of earlier drafts was motivated only by the (now
removed) expensive answerability channel; ``Index.retrieve`` keeps the
``shortlist_n`` parameter for interface stability, but it is a no-op at
the corpus sizes in this paper (one conversation, or one document's
RAPTOR tree).

This module is shared by ``MemoryStore`` (flat note store) and
``TreeIndex`` (RAPTOR collapsed tree): both build a list of
``Candidate`` and call :func:`two_channel_retrieve`.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from costrag.core.score import normalize_per_query, pr_rrf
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


_PEAK_K = 10  # PR-RRF peak-ratio confidence window


def two_channel_retrieve(
    q_embed: list[float],
    q_tokens: list[str],
    candidates: list[Candidate],
    k: int,
) -> list[tuple[str, ChannelScore]]:
    """Score every candidate on both channels, fuse via PR-RRF, return top-k.

    Both channels are computed over the *entire* candidate set, then merged
    by Peak-Ratio Reciprocal Rank Fusion (``score.pr_rrf``): each channel's
    vote weight is set by the peakedness of its own score distribution, so a
    flat (low-confidence) channel is automatically down-weighted. This is a
    rank-based fusion — it is robust to the incommensurate score scales of
    BM25 (keyword) and cosine similarity (semantic).

    The returned ``ChannelScore`` values are the per-query min-max
    normalized channel scores — kept for the SGT gate, which calibrates and
    decides on the score-level ``min_fusion``; the *ordering*, however, is
    PR-RRF's.

    Returns
    -------
    list[(node_id, ChannelScore)]
        Top-k pairs in PR-RRF-fused rank order.
    """
    if not candidates:
        return []

    sem = [cosine(q_embed, c.embedding) for c in candidates]
    kw = _bm25_scores(q_tokens, [c.kw_tokens for c in candidates])

    raw = [
        ChannelScore(s_sem=sem[i], s_kw=kw[i])
        for i in range(len(candidates))
    ]
    norm = normalize_per_query(raw)
    ids = [c.node_id for c in candidates]
    score_by_id = dict(zip(ids, norm))

    # One ranked list per channel — PR-RRF measures each channel's
    # confidence from the peakedness of these distributions.
    sem_ranking = sorted(zip(ids, sem), key=lambda p: p[1], reverse=True)
    kw_ranking = sorted(zip(ids, kw), key=lambda p: p[1], reverse=True)

    # peak_k caps the confidence window at the genuinely-relevant head of
    # each list: BM25's long zero-score tail would otherwise make the
    # keyword channel look maximally peaked on every query.
    fused = pr_rrf(
        [sem_ranking, kw_ranking],
        K=len(candidates),
        peak_k=_PEAK_K,
    )
    return [(nid, score_by_id[nid]) for nid, _ in fused[:k]]



def _bm25_scores(q_tokens: list[str], corpus_tokens: list[list[str]]) -> list[float]:
    """BM25 score of the query against each tokenized document."""
    from rank_bm25 import BM25Okapi

    if not corpus_tokens:
        return []
    # BM25Okapi requires every document to be non-empty.
    safe = [toks if toks else ["<empty>"] for toks in corpus_tokens]
    bm25 = BM25Okapi(safe)
    return [float(s) for s in bm25.get_scores(q_tokens)]
