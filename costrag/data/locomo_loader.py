"""LoCoMo loader — ported from ``references/A-mem/load_dataset.py``.

LoCoMo (``locomo10``) is a set of long, multi-session dialogues, each
with a QA bank of five categories: 1 multi-hop, 2 temporal, 3 open-domain,
4 single-hop, 5 adversarial.

Category-5 (adversarial) questions carry a **false premise** (they attribute
one speaker's experience to another). The correct answer is to recognise the
premise as unsupported — so the gold is "Not mentioned in the conversation";
the dataset's ``adversarial_answer`` is the *distractor*, kept as the second
option of the 2-choice protocol (see ``costrag.eval.cat5``).

``load_locomo`` returns one :class:`Conversation` per dialogue, with
turns flattened in session order; ``ConvTurn.memory_text()`` is the
string ingested into the memory store.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Optional, Union

from costrag.data.types import Conversation, ConvTurn, QAItem
from costrag.eval.cat5 import NOT_MENTIONED, cat5_choices

# The locomo10 dataset shipped with the A-MEM reference repo.
_DEFAULT_PATH = (
    Path(__file__).resolve().parents[3]
    / "references"
    / "A-mem"
    / "data"
    / "locomo10.json"
)


def _parse_turns(conv_data: dict) -> list[ConvTurn]:
    """Flatten all sessions of one conversation into ordered turns."""
    # Only real numbered session keys (``session_3``) carry turn lists;
    # keys like ``session_summary`` or ``session_3_date_time`` must be
    # skipped — ``int(k.split("_")[1])`` would crash on them.
    session_ids = sorted(
        int(m.group(1))
        for k, v in conv_data.items()
        if (m := re.fullmatch(r"session_(\d+)", k)) and isinstance(v, list)
    )
    turns: list[ConvTurn] = []
    for sid in session_ids:
        date_time = conv_data.get(f"session_{sid}_date_time", "")
        for turn in conv_data.get(f"session_{sid}", []):
            text = turn.get("text", "")
            if "blip_caption" in turn:  # image turn — fold caption into text
                caption = f"[Image: {turn['blip_caption']}]"
                text = f"{caption} {text}".strip()
            turns.append(
                ConvTurn(
                    speaker=turn.get("speaker", ""),
                    text=text,
                    session_id=sid,
                    date_time=date_time,
                    dia_id=turn.get("dia_id", ""),
                )
            )
    return turns


def load_locomo(path: Optional[Union[str, Path]] = None) -> list[Conversation]:
    """Load LoCoMo conversations with their QA banks.

    Parameters
    ----------
    path : dataset JSON path; defaults to the locomo10 file in
           ``references/A-mem/data``.
    """
    path = Path(path) if path else _DEFAULT_PATH
    if not path.exists():
        raise FileNotFoundError(f"LoCoMo dataset not found at {path}")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    conversations: list[Conversation] = []
    for idx, sample in enumerate(data):
        conv_id = str(idx)
        turns = _parse_turns(sample["conversation"])
        qa: list[QAItem] = []
        for qi, q in enumerate(sample.get("qa", [])):
            category = int(q.get("category", 0) or 0)
            qa_id = f"{conv_id}_q{qi}"
            choices: Optional[list[str]] = None
            if category == 5:
                # Adversarial: false-premise question. Correct answer is to
                # recognise it as unsupported; adversarial_answer is the
                # distractor in the 2-choice protocol (costrag.eval.cat5).
                gold: Optional[str] = NOT_MENTIONED
                adv = q.get("adversarial_answer")
                if adv:
                    choices = cat5_choices(str(adv), qa_id)
            else:
                gold = q.get("answer")
            qa.append(
                QAItem(
                    qa_id=qa_id,
                    question=q["question"],
                    answer="" if gold is None else str(gold),
                    category=category,
                    choices=choices,
                    evidence=list(q.get("evidence", []) or []),
                )
            )
        conversations.append(Conversation(conv_id=conv_id, turns=turns, qa=qa))
    return conversations
