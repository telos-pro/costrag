"""Evaluation metrics shared across datasets.

Implements:

* ``token_f1``  — word-level F1 (standard QA metric)
* ``exact_match`` — strict EM
* ``rouge_l`` — longest-common-subsequence F-measure (self-contained)
* ``rouge_2`` — bigram-overlap F-measure (self-contained)
* ``bert_f1`` — BERTScore F1 (optional; needs the ``bert-score`` package)
* ``sbert_sim`` — SBERT cosine similarity (reuses the run's embedder)

Each metric returns a float in [0, 1] (``bert_f1`` may return ``None``
when the optional package is missing). For multi-reference datasets
(e.g., NarrativeQA), call the metric against each reference and take
the max.
"""

from __future__ import annotations

import re
import string
from collections import Counter


# ---------------------------------------------------------------------------
# Normalization (SQuAD-style)
# ---------------------------------------------------------------------------


def _normalize(text: str) -> str:
    text = text.lower()
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = "".join(ch for ch in text if ch not in string.punctuation)
    return " ".join(text.split())


# ---------------------------------------------------------------------------
# Word-level F1
# ---------------------------------------------------------------------------


def token_f1(prediction: str, references: list[str]) -> float:
    """Max word-level F1 across references."""
    pred_tokens = _normalize(prediction).split()
    if not references:
        return 0.0
    best = 0.0
    for ref in references:
        ref_tokens = _normalize(ref).split()
        # Standard SQuAD-style F1, with one correction: an empty
        # prediction (or empty reference) scores 0.0. The textbook SQuAD
        # rule returns 1.0 when *both* sides are empty, which here would
        # reward abstention — and CostRAG's QAItem has no explicit
        # no-answer label to legitimize that. So an empty prediction is
        # always wrong.
        if not pred_tokens or not ref_tokens:
            f1 = 0.0
        else:
            common = Counter(pred_tokens) & Counter(ref_tokens)
            num_same = sum(common.values())
            if num_same == 0:
                f1 = 0.0
            else:
                precision = num_same / len(pred_tokens)
                recall = num_same / len(ref_tokens)
                f1 = 2 * precision * recall / (precision + recall)
        if f1 > best:
            best = f1
    return best


# ---------------------------------------------------------------------------
# Exact match
# ---------------------------------------------------------------------------


def exact_match(prediction: str, references: list[str]) -> float:
    """1.0 if normalized prediction matches any reference, else 0.0."""
    p = _normalize(prediction)
    return float(any(p == _normalize(r) for r in references))


# ---------------------------------------------------------------------------
# ROUGE-L (simple LCS implementation)
# ---------------------------------------------------------------------------


def _lcs_length(a: list[str], b: list[str]) -> int:
    if not a or not b:
        return 0
    dp = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            if a[i - 1] == b[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
    return dp[len(a)][len(b)]


def rouge_l(prediction: str, references: list[str]) -> float:
    """ROUGE-L F-measure, max over references."""
    pred = _normalize(prediction).split()
    if not pred or not references:
        return 0.0
    best = 0.0
    for ref in references:
        r_tok = _normalize(ref).split()
        if not r_tok:
            continue
        lcs = _lcs_length(pred, r_tok)
        if lcs == 0:
            continue
        precision = lcs / len(pred)
        recall = lcs / len(r_tok)
        f = 2 * precision * recall / (precision + recall)
        if f > best:
            best = f
    return best


# ---------------------------------------------------------------------------
# ROUGE-2 (bigram overlap F-measure)
# ---------------------------------------------------------------------------


def _bigrams(tokens: list[str]) -> list[tuple[str, str]]:
    return list(zip(tokens, tokens[1:]))


def rouge_2(prediction: str, references: list[str]) -> float:
    """ROUGE-2 F-measure (bigram overlap), max over references.

    Self-contained — matches A-MEM's ``rouge2_f`` in spirit but avoids
    the ``rouge-score`` dependency, consistent with ``rouge_l`` above.
    """
    pred = _bigrams(_normalize(prediction).split())
    if not pred or not references:
        return 0.0
    best = 0.0
    pred_counts = Counter(pred)
    for ref in references:
        r_tok = _bigrams(_normalize(ref).split())
        if not r_tok:
            continue
        overlap = sum((pred_counts & Counter(r_tok)).values())
        if overlap == 0:
            continue
        precision = overlap / len(pred)
        recall = overlap / len(r_tok)
        f = 2 * precision * recall / (precision + recall)
        if f > best:
            best = f
    return best


# ---------------------------------------------------------------------------
# Semantic metrics (BERTScore, SBERT cosine) — consolidated from A-MEM
# ---------------------------------------------------------------------------

_BERT_SCORER = None  # cached BERTScorer; loaded lazily on first use


def bert_f1(prediction: str, references: list[str]) -> float | None:
    """BERTScore F1, max over references.

    Returns ``None`` if the optional ``bert-score`` package is not
    installed, so callers can render the column as "-" rather than 0.
    An empty prediction/reference scores 0.0 (consistent with token_f1).
    """
    global _BERT_SCORER
    pred = prediction.strip()
    refs = [r for r in references if r and r.strip()]
    if not pred or not refs:
        return 0.0
    try:
        if _BERT_SCORER is None:
            from bert_score import BERTScorer

            _BERT_SCORER = BERTScorer(lang="en", rescale_with_baseline=False)
    except ImportError:
        return None
    # Score the prediction against every reference; take the best F1.
    _, _, f1 = _BERT_SCORER.score([pred] * len(refs), refs)
    return float(f1.max())


def sbert_sim(prediction: str, references: list[str], embedder) -> float:
    """Max SBERT cosine similarity between prediction and references.

    ``embedder`` is any object with an ``embed(list[str]) -> list[list]``
    method (e.g. ``SentenceTransformerEmbedder``); reusing the run's
    embedder avoids loading a second model.
    """
    pred = prediction.strip()
    refs = [r for r in references if r and r.strip()]
    if not pred or not refs:
        return 0.0
    import math

    vecs = embedder.embed([pred] + refs)
    pv = vecs[0]
    pn = math.sqrt(sum(x * x for x in pv))
    if pn == 0.0:
        return 0.0
    best = 0.0
    for rv in vecs[1:]:
        rn = math.sqrt(sum(x * x for x in rv))
        if rn == 0.0:
            continue
        cos = sum(a * b for a, b in zip(pv, rv)) / (pn * rn)
        if cos > best:
            best = cos
    return best
