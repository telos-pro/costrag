from types import SimpleNamespace

from costrag.core.gate import GateHistory
from costrag.backends.base import MockLLMClient, Usage
from costrag.controller.planner import Planner
from costrag.data.types import QAItem
from costrag.experiments.longdoc_eval import (
    _PlannerOnlyGate,
    _cost_breakdown,
    _select_documents,
    _select_qa_items,
)
from costrag.instrumentation.token_log import CallRecord, TokenLog


class _RecordingLLM(MockLLMClient):
    def _raw_call(self, prompt, **kwargs):
        self.kwargs = kwargs
        return "final_answer", Usage(1, 1)


def test_sgt_off_and_question_level_resume():
    decision = _PlannerOnlyGate().decide([], GateHistory(), (0.0, 0.0))
    assert not decision.decisive and decision.action is None

    doc = SimpleNamespace(qa=[
        QAItem(qa_id=f"q{i}", question="?", answer="a") for i in range(4)
    ])
    selected = _select_qa_items(doc, qa_limit=4, done_qa_ids={"q0"}, remaining=2)
    assert [qa.qa_id for qa in selected] == ["q1", "q2"]


def test_seeded_sampling_is_stable_across_resume():
    docs = [
        SimpleNamespace(
            doc_id=f"d{i}",
            qa=[QAItem(qa_id=f"d{i}q{j}", question="?", answer="a")
                for j in range(8)],
        )
        for i in range(6)
    ]
    sampled_docs = _select_documents(docs, 3, 2027, "test")
    assert [d.doc_id for d in sampled_docs] == [
        d.doc_id for d in _select_documents(docs, 3, 2027, "test")
    ]
    first = _select_qa_items(sampled_docs[0], 4, set(), None, 2027)
    resumed = _select_qa_items(
        sampled_docs[0], 4, {first[0].qa_id}, None, 2027
    )
    assert [qa.qa_id for qa in resumed] == [qa.qa_id for qa in first[1:]]


def test_index_build_cost_is_not_charged_per_query(tmp_path):
    path = tmp_path / "usage.jsonl"
    log = TokenLog(path)
    for query_id, latency in (("__build__doc", 2000.0), ("q1", 1000.0)):
        log.append(CallRecord(
            timestamp=0.0, query_id=query_id, stage="summary",
            model="deepseek-v4-flash", tier="budget",
            tokens_in=100, tokens_out=10, latency_ms=latency,
        ))
    log.close()
    query_cost, query_seconds, build_cost = _cost_breakdown(path)
    assert query_cost > 0 and build_cost > 0 and query_seconds == 1.0


def test_planner_uses_deterministic_decoding(tmp_path):
    llm = _RecordingLLM(TokenLog(tmp_path / "usage.jsonl"))
    Planner(llm).choose(
        query="q", accumulated_x="", frontier_summary="",
        round_idx=1, l_max=3,
    )
    assert llm.kwargs["temperature"] == 0.0
    llm.token_log.close()
