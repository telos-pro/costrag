"""Unit tests for the multiple-choice helper (``costrag.eval.mcq``)."""

from __future__ import annotations

from costrag.eval.mcq import format_mcq_prompt, match_choice, quality_accuracy

_CHOICES = [
    "He was afraid of the dark",
    "He wanted to find the treasure",
    "He was following his sister",
    "He had no choice",
]


def test_format_mcq_prompt_lists_all_options() -> None:
    prompt = format_mcq_prompt("Why?", "some context", _CHOICES)
    for i, c in enumerate(_CHOICES):
        assert f"{i + 1}. {c}" in prompt
    assert "some context" in prompt
    assert "Why?" in prompt


def test_match_choice_exact() -> None:
    assert match_choice("He wanted to find the treasure", _CHOICES) == 1
    # Normalization: case / articles / punctuation are ignored.
    assert match_choice("he WANTED to find treasure.", _CHOICES) == 1


def test_match_choice_substring() -> None:
    # A verbose reply that contains an option verbatim.
    pred = "The answer is: He was afraid of the dark, clearly."
    assert match_choice(pred, _CHOICES) == 0


def test_match_choice_fuzzy() -> None:
    # No exact/substring hit — falls back to best word-overlap.
    assert match_choice("following sister around", _CHOICES) == 2


def test_match_choice_empty() -> None:
    assert match_choice("", _CHOICES) == -1
    assert match_choice("answer", []) == -1


def test_quality_accuracy() -> None:
    gold = _CHOICES[1]
    assert quality_accuracy("He wanted to find the treasure", gold, _CHOICES) == 1.0
    assert quality_accuracy("He was afraid of the dark", gold, _CHOICES) == 0.0
    assert quality_accuracy("", gold, _CHOICES) == 0.0
