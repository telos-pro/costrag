"""Multiple-choice (N-option) QA support — used by QuALITY.

LoCoMo's adversarial protocol (``costrag.eval.cat5``) is a fixed *2-choice*
selection. QuALITY is long-document multiple-choice with **four** options, so
it needs a generic N-option prompt and a way to map the model's free-text
reply back to one of the options for scoring.

This module is deliberately separate from ``cat5.py`` so the LoCoMo 2-choice
prompt stays byte-identical (a fair-comparison invariant — see ``EVAL.md §5``).

* ``format_mcq_prompt``  — build the N-option answer prompt.
* ``match_choice``       — map a free-text prediction to an option index.
* ``quality_accuracy``   — 1.0 iff the matched option is the gold option.
"""

from __future__ import annotations

from costrag.data.eval import _normalize, token_f1

_MCQ_PROMPT = (
    "Based on the context below, answer the question by selecting the single "
    "best option. Reply with exactly one of the options, copied verbatim, and "
    "nothing else.\n\n"
    "CONTEXT:\n{context}\n\n"
    "QUESTION: {question}\n\n"
    "OPTIONS:\n{options}\n\n"
    "ANSWER:"
)


def format_mcq_prompt(question: str, context: str, choices: list[str]) -> str:
    """Build the N-option multiple-choice answer prompt.

    Options are listed one per line, prefixed ``1.``, ``2.``, ... — the index
    is only a visual aid; the model is asked to copy the option text verbatim
    so the reply can be matched without parsing a letter/number.
    """
    options = "\n".join(f"{i + 1}. {c}" for i, c in enumerate(choices))
    return _MCQ_PROMPT.format(context=context, question=question, options=options)


def match_choice(prediction: str, choices: list[str]) -> int:
    """Map a free-text prediction to the index of the option it best matches.

    Cascade (first hit wins):

    1. **Exact** — normalized prediction equals a normalized option.
    2. **Substring** — a normalized option is contained in (or contains) the
       normalized prediction; the longest such option wins.
    3. **Fuzzy** — the option with the highest word-level F1 vs. the prediction.

    Returns ``-1`` when ``choices`` is empty or the prediction is blank.
    """
    if not choices or not prediction.strip():
        return -1
    norm_pred = _normalize(prediction)
    norm_choices = [_normalize(c) for c in choices]

    for i, nc in enumerate(norm_choices):
        if nc and nc == norm_pred:
            return i

    substring_hits = [
        i
        for i, nc in enumerate(norm_choices)
        if nc and (nc in norm_pred or norm_pred in nc)
    ]
    if substring_hits:
        return max(substring_hits, key=lambda i: len(norm_choices[i]))

    scores = [token_f1(prediction, [c]) for c in choices]
    best = max(range(len(choices)), key=lambda i: scores[i])
    return best if scores[best] > 0.0 else -1


def quality_accuracy(prediction: str, gold: str, choices: list[str]) -> float:
    """QuALITY accuracy: 1.0 iff the prediction matches the gold option.

    The prediction is resolved to an option via :func:`match_choice`; the
    result is correct only if that option is (normalized-)equal to ``gold``.
    """
    idx = match_choice(prediction, choices)
    if idx < 0:
        return 0.0
    return float(_normalize(choices[idx]) == _normalize(gold))
