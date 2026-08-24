"""Fixed-model LLM judge for LoCoMo (and other open-ended QA).

LoCoMo's pre-registered primary metric is **LLM-judge accuracy** (``EVAL.md``
§5): a fixed judge model scores each prediction against the gold answer(s)
as binary correct / incorrect.

Protocol enforced here:

* **Fixed judge model**, temperature 0 — deterministic verdicts.
* **Anti-self-preference**: the judge model must differ from the system's
  generator model. The caller asserts this via :func:`assert_distinct`.
* **Disk cache** keyed by ``hash(question, gold, prediction)`` so re-runs and
  re-judging never re-call the judge.
* **Judge cost is an evaluation expense, not a system cost** — the judge is
  given its *own* :class:`~costrag.instrumentation.token_log.TokenLog`, so
  judge ``$`` never enters any system's per-query cost.

The judge is invoked *after* answering completes (a post-judge pass), so it
is fully decoupled from the answer pipeline.
"""

from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path
from typing import Optional

from costrag.backends.base import LLMClient
from costrag.instrumentation.stage_tag import query_context, stage_tag

# Pre-registered judge model (EVAL.md §11). Held constant across every
# system, dataset and run. Chosen NOT to coincide with any backbone under
# test (gpt-4o is now a backbone), so the anti-self-preference rule never
# forces a per-run judge swap.
JUDGE_MODEL = "gpt-5"

_PROMPT = """\
You are grading an answer to a question about a long conversation.

Question: {question}
Reference answer(s): {gold}
Predicted answer: {prediction}

Is the predicted answer CORRECT? It is correct if it conveys the same
essential information as a reference answer, even if phrased differently,
abbreviated, or more/less verbose. It is incorrect if it states a different
fact, contradicts the reference, or fails to answer.

Respond with a JSON object: {{"correct": true or false, "reason": "<one short sentence>"}}
"""


def assert_distinct(judge_model: str, generator_model: str) -> None:
    """Refuse to judge a system with the judge's own model (self-preference)."""
    if judge_model == generator_model:
        raise ValueError(
            f"Judge model {judge_model!r} equals the system generator model — "
            f"anti-self-preference protocol forbids this (EVAL.md §5)."
        )


def _norm(text: str) -> str:
    return " ".join((text or "").split()).strip()


def verdict_key(
    question: str, gold: list[str] | str, prediction: str, judge_model: str
) -> str:
    """Stable cache key for one (question, gold, prediction, judge) tuple.

    The judge model is part of the key: verdicts from different judges are
    not interchangeable, so a judge swap must not reuse stale verdicts.
    """
    gold_str = " || ".join(gold) if isinstance(gold, (list, tuple)) else str(gold)
    payload = (
        f"{judge_model}\x1f{_norm(question)}\x1f"
        f"{_norm(gold_str)}\x1f{_norm(prediction)}"
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class LLMJudge:
    """Cached, thread-safe fixed-model LLM judge.

    Parameters
    ----------
    llm        : an :class:`LLMClient` built on :data:`JUDGE_MODEL`, with its
                 own ``TokenLog`` (judge cost is kept off every system's log).
    cache_path : JSONL verdict cache; created if absent. Survives across runs.
    """

    def __init__(self, llm: LLMClient, cache_path: str | Path) -> None:
        self.llm = llm
        self.cache_path = Path(cache_path)
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._cache: dict[str, dict] = {}
        self.calls = 0  # genuine judge LLM calls this process (cache misses)
        if self.cache_path.exists():
            for line in self.cache_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    self._cache[rec["key"]] = {
                        "correct": bool(rec["correct"]),
                        "reason": rec.get("reason", ""),
                    }
                except (json.JSONDecodeError, KeyError):
                    continue

    def _persist(self, key: str, verdict: dict) -> None:
        line = json.dumps({"key": key, **verdict}, ensure_ascii=False)
        with open(self.cache_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def _raw_judge(self, question: str, gold_str: str, prediction: str) -> dict:
        prompt = _PROMPT.format(
            question=question, gold=gold_str, prediction=prediction
        )
        # Tag the call stage=judge; judge cost is reported separately and
        # excluded from every system's $/query (EVAL.md §5).
        # reasoning_effort="low": correctness grading is a simple semantic
        # check — "low" keeps verdict quality while cutting ~30% of the
        # reasoning tokens vs the default effort.
        # max_tokens is generous: a reasoning judge still spends part of the
        # budget on hidden reasoning tokens before emitting the JSON.
        with query_context("__judge__"), stage_tag("judge"):
            raw = self.llm.call(
                prompt,
                max_tokens=4000,
                temperature=0.0,
                json_mode=True,
                reasoning_effort="low",
            )
        try:
            obj = json.loads(raw)
            return {
                "correct": bool(obj.get("correct", False)),
                "reason": str(obj.get("reason", ""))[:300],
            }
        except (json.JSONDecodeError, AttributeError):
            # Conservative fallback: a verdict we cannot parse is not a
            # correct verdict. Surfaced via the reason string.
            return {"correct": False, "reason": "judge: unparseable response"}

    def judge(
        self,
        question: str,
        gold: list[str] | str,
        prediction: str,
        *,
        errored: bool = False,
    ) -> dict:
        """Return ``{"correct": bool, "reason": str}`` for one prediction.

        Empty / errored predictions are scored incorrect without an LLM call.
        Verdicts are cached on disk and in memory.
        """
        if errored or not _norm(prediction):
            return {"correct": False, "reason": "empty or errored prediction"}

        gold_list = list(gold) if isinstance(gold, (list, tuple)) else [str(gold)]
        gold_str = " || ".join(g for g in gold_list if g) or "(none)"
        key = verdict_key(question, gold_list, prediction, self.llm.model)

        with self._lock:
            cached = self._cache.get(key)
        if cached is not None:
            return dict(cached)

        verdict = self._raw_judge(question, gold_str, prediction)
        with self._lock:
            # Another thread may have judged the same triple concurrently;
            # first writer wins, both return an equivalent verdict.
            if key not in self._cache:
                self._cache[key] = verdict
                self.calls += 1
                self._persist(key, verdict)
            else:
                verdict = dict(self._cache[key])
        return verdict
