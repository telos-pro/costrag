"""Smoke example: PR-RRF retrieval, SGT gate, ADM materialization.

Runs end-to-end on a 6-note toy memory with deterministic embeddings.
Requires nothing beyond the costrag package (no API keys, no network,
no external retrieval/embedding backends).

What this script demonstrates
-----------------------------
1. **Two-channel retrieval + PR-RRF fusion**
   `two_channel_retrieve` scores every candidate on dense cosine
   (semantic) and BM25 (keyword), then merges the two rankings with
   Peak-Ratio Reciprocal Rank Fusion. The peakedness of each channel's
   score distribution sets its vote weight.

2. **Score-Gated Termination (SGT)**
   `ScoreGate` calibrates (theta_high, theta_low) from the per-query
   shortlist and classifies the top-k frontier as accept / planner /
   failure WITHOUT invoking any LLM.

3. **Access-Driven Materialization (ADM)**
   `MaterializationScheduler` defers the link-relation judge until the
   note is selected for READ_DEPTH. A `StubLinkJudge` (no network) is
   used so the gating logic, not the LLM, is what is being demonstrated.

Run:
    python examples/smoke.py
"""

from __future__ import annotations

from costrag.core.gate import GateHistory, ScoreGate
from costrag.core.lifecycle import MaterializationScheduler
from costrag.core.score import min_fusion
from costrag.core.types import Action, MemoryNote
from costrag.index.retriever import Candidate, tokenize, two_channel_retrieve


# ---------------------------------------------------------------------------
# Toy corpus: each note "votes" on a small set of keywords plus a
# deterministic 4-d embedding. No model, no network.
# ---------------------------------------------------------------------------

NOTES = [
    ("n1", "Alice met Bob at the coffee shop on Tuesday.",       [1, 0, 0, 0]),
    ("n2", "Bob mentioned a new project about graph databases.", [1, 1, 0, 0]),
    ("n3", "Carol joined the project as a graph specialist.",    [0, 1, 0, 0]),
    ("n4", "The team scheduled a kickoff meeting on Friday.",    [0, 0, 1, 0]),
    ("n5", "Dave brought coffee to the kickoff meeting.",        [1, 0, 1, 0]),
    ("n6", "Erin will lead onboarding for new graph engineers.", [0, 1, 0, 1]),
]


def make_candidates() -> list[Candidate]:
    return [
        Candidate(node_id=nid, embedding=[float(x) for x in emb], kw_tokens=tokenize(text))
        for nid, text, emb in NOTES
    ]


def make_notes() -> dict[str, MemoryNote]:
    notes: dict[str, MemoryNote] = {}
    for nid, text, emb in NOTES:
        notes[nid] = MemoryNote(
            id=nid,
            text=text,
            time=0.0,
            embedding=[float(x) for x in emb],
            keywords=tokenize(text),
            candidates=[other for other, _, _ in NOTES if other != nid][:3],
        )
    return notes


# ---------------------------------------------------------------------------
# Stub link judge so ADM can be exercised without an LLM.
# ---------------------------------------------------------------------------

class StubLinkJudge:
    """Returns a canned {idx -> relation} dict; counted by the scheduler."""

    def __init__(self) -> None:
        self.calls = 0

    def judge_links(self, text: str, candidate_texts: list[str]) -> dict[str, str]:
        self.calls += 1
        return {str(i): "related" for i in range(len(candidate_texts))}


# ---------------------------------------------------------------------------
# Main demo
# ---------------------------------------------------------------------------

def main() -> int:
    query = "Who is working on the graph project?"
    q_tokens = tokenize(query)
    q_embed = [0.0, 1.0, 0.0, 0.0]  # leans on "graph/project" dimension

    candidates = make_candidates()
    ranked = two_channel_retrieve(q_embed, q_tokens, candidates, k=4)

    print("=== Query ===")
    print(f"  {query!r}")
    print(f"  tokens={q_tokens}")
    print(f"  embedding={q_embed}\n")

    print("=== PR-RRF fused top-4 ===")
    for rank, (nid, cs) in enumerate(ranked, 1):
        text = next(t for n, t, _ in NOTES if n == nid)
        print(f"  {rank}. {nid}  s_sem={cs.s_sem:.3f}  s_kw={cs.s_kw:.3f}  "
              f"min={min_fusion(cs):.3f}  {text!r}")
    print()

    # SGT gate: calibrate from the full shortlist, decide on top-k.
    shortlist = [cs for _, cs in ranked]
    gate = ScoreGate(alpha=1.5, k_topk=4)
    theta_high, theta_low = gate.calibrate(shortlist)
    history = GateHistory(round=1, last_action=None, has_evidence=False)
    decision = gate.decide(
        top_k=shortlist, thresholds=(theta_high, theta_low), history=history
    )

    print("=== SGT (no LLM) ===")
    print(f"  theta_high={theta_high:.3f}  theta_low={theta_low:.3f}")
    print(f"  decision: action={decision.action.value}  rule={decision.reason}")
    saved_llm_call = decision.action != Action.PLANNER_LLM
    print(f"  planner LLM invoked: {not saved_llm_call}\n")

    # ADM: feed the gate's chosen note through the materialization scheduler.
    notes = make_notes()
    judge = StubLinkJudge()
    scheduler = MaterializationScheduler(llm=judge, enable_links=True)
    top_nid = ranked[0][0]
    top_note = notes[top_nid]
    print("=== ADM (lazy link materialization) ===")
    print(f"  top note: {top_nid}  state(before)={top_note.state.value}  "
          f"links(before)={top_note.links}")
    materialized = scheduler.on_read_depth(top_note, lambda cid: notes[cid].text)
    print(f"  on_read_depth -> materialized={materialized}  judge_calls={judge.calls}")
    print(f"  state(after)={top_note.state.value}  links(after)={top_note.links}")
    print(f"  scheduler.stats={scheduler.stats}")

    # Hit it again — second access should NOT re-judge (lazy + one-shot).
    materialized2 = scheduler.on_read_depth(top_note, lambda cid: notes[cid].text)
    print(f"  second on_read_depth -> materialized={materialized2}  "
          f"judge_calls={judge.calls}  (no re-judgment)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
