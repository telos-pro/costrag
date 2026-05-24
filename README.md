# CostRAG

**Cost-Stratified RAG: free-signal gating and demand-driven materialization.**

CostRAG is a research prototype of a retrieval-augmented generation
controller that reduces LLM cost on long-context and long-conversation
tasks via two mechanisms:

- **SGT — Score-Gated Termination.** The two-channel min-fusion score
  distribution gates planner-LLM invocation. Deterministic rules
  eliminate calls in saturation, failure, and forced-action states; only
  ambiguous frontiers reach the planner. The gate has no LLM
  dependency, no side effects, and is deterministic given its inputs.

- **ADM — Access-Driven Materialization.** The expensive write-side
  link-relation judgment is deferred until the corresponding memory note
  is selected for depth-following (`READ_DEPTH`). Writes only do cheap
  embedding + cosine link-candidate computation; the LLM judge runs
  lazily on first access, and never again.

The two channels (semantic + keyword) are fused at rank level by
**Peak-Ratio Reciprocal Rank Fusion (PR-RRF)**, which sets each
channel's vote weight from the peakedness of its own score distribution.

## Quickstart

```bash
pip install -e .
python examples/smoke.py
```

The smoke example uses a 6-note toy memory with deterministic
embeddings and a stub link judge — no API keys, no network, no external
backends. It prints the PR-RRF fused ranking, the SGT decision and rule
that fired, and the ADM scheduler's state before/after a first and
second `READ_DEPTH` access.

## Layout

```
costrag/
  core/             Algorithm primitives (no LLM, no I/O):
                      gate.py        SGT (ScoreGate, GateHistory)
                      lifecycle.py   ADM (MaterializationScheduler)
                      score.py       min_fusion, softmin_fusion, pr_rrf
                      pr_rrf.py      Peak-Ratio RRF reference impl
                      trajectory.py  Per-query loop trajectory record
                      budget.py      Cost accounting primitives
                      types.py       Action, ChannelScore, GateDecision,
                                     MemoryNote, NodeState, TreeNode
  controller/       Planner loop: orchestrates SGT + planner LLM + ADM
  index/            Retrieval surface:
                      retriever.py   two_channel_retrieve + PR-RRF
                      memory.py      A-MEM-style note store (lazy links)
                      tree.py        Hybrid RAPTOR tree (optional)
                      base.py        Index abstract interface
                      materialize.py Materialization helpers
  backends/         LLM client abstraction + OpenAI client + pricing
                    (every call routed through stage-tagged token log)
  instrumentation/  Decoupled cost reporting:
                      token_log.py   Append-only JSONL call records
                      stage_tag.py   Context-managed stage tagging
                      attributor.py  Post-hoc per-stage cost attribution
                      reports.py     Stage/mechanism breakdown tables
  tests/            Pytest unit tests for budget, gate, lifecycle,
                    pr_rrf, score.
examples/
  smoke.py          Self-contained end-to-end demo (no API key needed).
```

## Optional external dependencies

`index/tree.py` wraps an external RAPTOR repository and `index/memory.py`
wraps an external A-MEM repository. **Neither is required** by the smoke
example, the unit tests, or any of the SGT/ADM/PR-RRF mechanisms in
`core/`. If you want to run those two index backends, place the upstream
sources at `references/raptor/` and `references/A-mem/` respectively
(both overridable via environment variables documented in the modules).

## Tests

```bash
pytest tests/
```

Covers ADM scheduling (`test_lifecycle.py`), SGT rule firing
(`test_gate.py`), PR-RRF fusion (`test_pr_rrf.py`, `test_score.py`), and
budget accounting (`test_budget.py`).

## License

MIT. See `LICENSE`.
