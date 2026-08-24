"""The five pre-registered predictions (DESIGN.md §7.5).

These predictions are committed BEFORE experiments run. After
experiments complete, this module verifies each prediction against
the produced numbers and emits a pass/fail report for §5 of the paper.

Predictions:

* F1: On NarrativeQA, ``C3`` (sem+kw) achieves ROUGE-1 within 1pt of
  ``C2`` (sem+ans+kw).
* F2: On LoCoMo + Sonnet 4.6, SGT reduces planner calls by ≥ 40% with
  F1 loss < 1pt.
* F3: On LoCoMo, ADM reduces write-side tokens by ≥ 60% with F1 loss
  < 1pt after warm-up.
* F4: Under $ accounting, SGT's cost saving > ADM's cost saving.
* F5: On GPT-4o-mini, SGT activates more aggressively than on Sonnet.

The pre-registration commitment is itself a paper contribution: most
RAG papers post-hoc rationalize their findings. CostRAG commits its
predictions before running experiments, then reports outcomes honestly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class Prediction:
    """One pre-registered prediction."""

    id: str
    text: str
    predicate: Callable[[dict], bool]


PREDICTIONS: list[Prediction] = [
    Prediction(
        id="F1",
        text="On NarrativeQA, sem+kw ROUGE-1 is within 1.0pt of sem+ans+kw.",
        predicate=lambda results: (
            abs(results["narrativeqa"]["sem+kw"]["rouge_1"]
                - results["narrativeqa"]["sem+ans+kw"]["rouge_1"]) <= 1.0
        ),
    ),
    Prediction(
        id="F2",
        text="On LoCoMo + sonnet-4-6, SGT reduces planner calls ≥ 40% with F1 loss < 1pt.",
        predicate=lambda results: (
            results["locomo"]["sonnet"]["+sgt"]["planner_call_reduction"] >= 0.40
            and results["locomo"]["sonnet"]["+sgt"]["f1_loss"] < 1.0
        ),
    ),
    Prediction(
        id="F3",
        text="On LoCoMo, ADM reduces write-side tokens ≥ 60% with F1 loss < 1pt (warm).",
        predicate=lambda results: (
            results["locomo"]["sonnet"]["+adm_warm"]["write_token_reduction"] >= 0.60
            and results["locomo"]["sonnet"]["+adm_warm"]["f1_loss"] < 1.0
        ),
    ),
    Prediction(
        id="F4",
        text="$ savings from SGT > $ savings from ADM on LoCoMo + sonnet-4-6.",
        predicate=lambda results: (
            results["locomo"]["sonnet"]["+sgt"]["dollar_savings"]
            > results["locomo"]["sonnet"]["+adm"]["dollar_savings"]
        ),
    ),
    Prediction(
        id="F5",
        text="On gpt-4o-mini, SGT fires more often than on sonnet-4-6.",
        predicate=lambda results: (
            results["locomo"]["gpt-4o-mini"]["+sgt"]["gate_fire_rate"]
            > results["locomo"]["sonnet"]["+sgt"]["gate_fire_rate"]
        ),
    ),
]


def verify(results: dict) -> list[tuple[str, str, str]]:
    """Run all predictions against the results dict.

    Each prediction lands in one of three distinct states:

    * ``"passed"``       — the predicate evaluated to True.
    * ``"failed"``       — the predicate evaluated to False (falsified).
    * ``"not_measured"`` — the required numbers were absent from
      ``results`` (``KeyError``/``TypeError``). This is *not* a
      falsification: the experiment simply hasn't produced that figure
      yet. Conflating it with ``"failed"`` would report unmeasured
      predictions as refuted.

    Returns
    -------
    list[(prediction_id, status, prediction_text)]
        ``status`` is one of ``"passed"`` / ``"failed"`` / ``"not_measured"``.
    """
    out: list[tuple[str, str, str]] = []
    for p in PREDICTIONS:
        try:
            status = "passed" if bool(p.predicate(results)) else "failed"
        except (KeyError, TypeError):
            status = "not_measured"
        out.append((p.id, status, p.text))
    return out
