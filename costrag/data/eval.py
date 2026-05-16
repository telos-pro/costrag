"""Evaluation metrics shared across datasets.

Implements:

* ``token_f1``  — word-level F1 (standard QA metric)
* ``exact_match`` — strict EM
* ``rouge_l`` — longest-common-subsequence F-measure (stub: relies on
  ``rouge-score`` package if installed, else falls back to a simple
  implementation)

Each metric returns a float in [0, 1]. For multi-reference datasets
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
        if not pred_tokens or not ref_tokens:
            f1 = 1.0 if pred_tokens == ref_tokens else 0.0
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
