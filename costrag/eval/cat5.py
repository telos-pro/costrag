"""LoCoMo category-5 (adversarial) 2-choice evaluation protocol.

LoCoMo's adversarial questions are **not** open-ended QA. The LoCoMo paper
(and the A-MEM reference, ``test_advanced.py`` — "follow the initial paper")
evaluate them as a **forced binary choice** between

    "Not mentioned in the conversation"   and   the question's adversarial_answer

with the ``adversarial_answer`` as the gold. The "adversarial" part is that
"Not mentioned" is a tempting distractor: many adversarial questions carry a
misleading premise.

Evaluating these with the generic open-ended prompt makes every system answer
"Not mentioned" ~95% of the time and score ~3%. This module builds the
2-choice prompt and the (deterministically shuffled) option pair so the
harness follows the published protocol.
"""

from __future__ import annotations

import hashlib

NOT_MENTIONED = "Not mentioned in the conversation"

_CHOICE_PROMPT = (
    "Based on the context below, answer the question by selecting the correct "
    "answer from the two options. Reply with exactly one of the two options, "
    "copied verbatim, and nothing else.\n\n"
    "CONTEXT:\n{context}\n\n"
    "QUESTION: {question}\n\n"
    "Select the correct answer: {opt0}  or  {opt1}\n\n"
    "ANSWER:"
)


def cat5_choices(adversarial_answer: str, qa_id: str) -> list[str]:
    """Return the two answer options for a category-5 question.

    Order is shuffled per ``qa_id`` (deterministic — avoids option-position
    bias without introducing run-to-run variance).
    """
    options = [NOT_MENTIONED, adversarial_answer]
    if int(hashlib.sha256(qa_id.encode("utf-8")).hexdigest(), 16) & 1:
        options.reverse()
    return options


def format_choice_prompt(question: str, context: str, choices: list[str]) -> str:
    """Build the 2-choice answer prompt for a category-5 question."""
    return _CHOICE_PROMPT.format(
        context=context, question=question, opt0=choices[0], opt1=choices[1]
    )
