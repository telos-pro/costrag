# CostRAG — Engineering Skeleton

> Living engineering document: code architecture, port manifest, implementation roadmap,
> build, and the **current implementation-status tracker**.
> Research design lives in [`DESIGN.md`](DESIGN.md) (v0.3 — two-channel `min(s_sem, s_kw)`);
> the evaluation subsystem is specified in [`EVAL.md`](EVAL.md). This file tracks
> *how it is built and how far along it is*.
>
> Status legend: ✅ done & tested · ◐ partial · ⛔ stub · ❌ missing · ♻ to be ported from `A-mem-raptor`

---

## 0. Build strategy: port, don't rewrite

The prior CIKM codebase at `/Users/george/Code/A-mem-raptor` already implements — and has
validated — A-MEM, the CostRAG controller, RAPTOR integration, dataset loaders, and evaluation.
CostRAG **reuses these as the substrate** and adds only its genuine contributions
(cost instrumentation, SGT, ADM, $-accounting), which are already built & tested under
`costrag/core/` + `costrag/instrumentation/`.

- **Home repo**: `costrag/`. The A-mem-raptor repo is a benchmark harness, not a library
  (hard-coded paths, 2.5k-line test driver) — so we **port clean modules into `costrag/`**
  and retrofit instrumentation, rather than importing it.
- **RAPTOR** (`/Users/george/Code/raptor`) is reused **as an external dependency**.
- This eliminates the original from-scratch "plumbing" phase and removes the
  baseline-reproduction risk (the prior `+52.1% F1` came from this exact code).

### 0.1 Port manifest

| Source (`A-mem-raptor`) | → `costrag/` target | Adaptation |
|---|---|---|
| `memory_layer.py` :: `AgenticMemorySystem`, `MemoryNote` | `index/memory.py` | retrofit instrumentation; **link judge → lazy (ADM)**; exclude memory evolution (A1) |
| `memory_layer.py` :: `HybridRetriever` (gated 2-stage) | `index/retriever.py` | reuse the cascade shape; **re-implement scoring as 2-channel strict `min(s_sem, s_kw)`** (prior α/τ gated-weighted version is discarded) |
| `memory_layer.py` :: `LLMController` (multi-backend) | `backends/*_client.py` | split per provider; every client subclasses the instrumented `LLMClient` |
| `tame/agent.py` :: `TAMEAgent` | `controller/loop.py`, `planner.py`, `actions.py` | keep read_breadth/read_depth/final_answer; **insert SGT gate before planner** |
| `load_dataset.py` + loaders in `test_advanced.py` | `data/*_loader.py` | direct port |
| `utils.py` (ROUGE/BLEU/BERTScore/F1) | `data/eval.py` | merge into existing `eval.py` |
| `/Users/george/Code/raptor` | external dependency | `index/tree.py` wraps it; 2-channel collapsed retrieval |

---

## 1. Module layout

```
costrag/
├── core/                    # Protocol layer — no LLM dependency
│   ├── types.py             # MemoryNote, TreeNode, ChannelScore, Action, GateDecision, NodeState
│   ├── score.py             # 2-channel min/softmin fusion, per-query norm, weakest-channel agreement
│   ├── gate.py              # ScoreGate — SGT, all 5 rules + per-query calibration
│   ├── lifecycle.py         # NodeState machine + MaterializationScheduler — ADM (link-only)
│   ├── budget.py            # Cost computation: tokens × price
│   └── trajectory.py        # Audit-log dataclass
│
├── index/
│   ├── base.py              # Index abstract interface
│   ├── tree.py              # 2-channel Hybrid RAPTOR (wraps external RAPTOR) — long-document scenario
│   ├── memory.py            # A-MEM note store, lazy links (ADM target) — long-conversation scenario
│   ├── retriever.py         # Cascaded 2-channel scoring: cheap shortlist → min-fusion top-K
│   └── materialize.py       # sync materialization (async reserved/future)
│
├── controller/              # CostRAG controller (ported)
│   ├── loop.py · actions.py · guards.py · planner.py
│
├── backends/                # LLM / embedder adapters
│   ├── base.py              # LLMClient (mandatory token logging) + MockLLMClient
│   ├── tier.py · pricing.py
│   ├── deepseek_client.py · openai_client.py · anthropic_client.py · local_client.py
│   └── embedder.py
│
├── instrumentation/         # token_log · stage_tag · attributor · reports
├── data/                    # dataset loaders + Conversation types
├── eval/                    # evaluation subsystem — see EVAL.md
│   ├── adapters/            # MemorySystemAdapter: costrag / amem / memgpt / memorybank
│   └── metrics.py · judge.py · cost.py · runner.py · report.py
├── experiments/ · configs/ · tests/ · cli.py
```

> `eval/` is system-agnostic: CostRAG (C0–C7) and the three baselines (A-MEM, MemGPT,
> MemoryBank) all run through one `MemorySystemAdapter` interface and one instrumented
> `LLMClient`, so absolute tokens/$ are comparable. Full spec: [`EVAL.md`](EVAL.md).

---

## 2. Key interfaces (stable)

- **`LLMClient.call(prompt, **kwargs) -> str`** — every LLM call; cost-logging mandatory.
- **`Index.retrieve(query, scheduler=None) -> list[(node_id, ChannelScore)]`** — scored candidates; optional ADM scheduler.
- **`ScoreGate.decide(c_t, history, thresholds) -> GateDecision`** — pure function; no LLM, no side effects.
- **`MaterializationScheduler.on_read_depth(note)`** — single ADM entry point (link materialization).

**Notes:**
- `ChannelScore` is two-channel: `s_sem`, `s_kw` only. No `s_ans`.
- `ScoreGate.calibrate(...)` derives `θ` from the size-N **shortlist** (review fix R-1, DESIGN §3.4).

---

## 3. Cost instrumentation contract

- Every `LLMClient` subclass writes a `CallRecord` to the active `TokenLog` on every call
  (enforced in non-overridable `LLMClient.call`).
- `stage_tag()` wraps every LLM-invoking code path. Stages: `summary / keyword / metadata /
  link_judge / planner / generator` (no `qgen` — answerability dropped).
- `cli.py analyze` aggregates JSONL → stage breakdowns + $-cost — pure post-processing.

---

## 4. Current implementation status

### 4.1 Module-level status

| Module | Status | Notes |
|---|---|---|
| `core/types.py` | ◐ | **Remove `TreeNode.questions / question_embeds`** (answerability dropped); `ChannelScore` → 2-channel |
| `core/score.py` | ◐ | min/softmin work; **drop 3-channel paths**, `weakest_channel_agreement` over 2 channels |
| `core/gate.py` | ◐ | 5 rules + calibration done — **apply R-1 (calibrate from shortlist `S`)** |
| `core/lifecycle.py` | ◐ | **Simplify: drop `on_hit`/`k_mat`/`hit_count`** (those were the answerability trigger); keep `on_read_depth` (link, `k_link=1`) |
| `core/budget.py` · `trajectory.py` | ✅ | cost math + audit log |
| `index/base.py` | ✅ | abstract interface |
| `index/tree.py` | ♻⛔ | port: wrap external RAPTOR, 2-channel retrieval |
| `index/memory.py` | ♻⛔ | port `AgenticMemorySystem`; lazy links; no evolution |
| `index/retriever.py` | ⛔ | re-implement 2-channel cascade (`cheap_shortlist` + `score_shortlist`) |
| `controller/*` | ◐♻ | `loop.py` works under Mock (remove dead `if False else`); port controller logic; insert SGT |
| `backends/base.py` · `tier.py` · `pricing.py` | ✅ | `LLMClient.call` + Mock + 2026 price table |
| `backends/{deepseek,openai,anthropic,local}_client.py` · `embedder.py` | ♻❌ | port from `LLMController` |
| `instrumentation/*` | ✅ | reports.py `pareto_figure` still ◐ |
| `data/eval.py` | ✅ | merge `A-mem-raptor/utils.py` metrics |
| `data/*_loader.py` | ♻⛔ | port from `load_dataset.py` |
| `experiments/` | ◐❌ | `prereg.py` → update to F1/F2/F3a/F3b/F4/F5/F6; e1 placeholder; e2–e7 missing |
| `configs/` | ◐ | **`c2` (3-channel) to delete**; `c0,c4,c5,c6` to add |

### 4.2 Method conditions — runnability

No condition runs end-to-end yet (retrieval + real backend + loaders not ported). Configs
present: `c1,c3,c7`. `c2` is **obsolete** (3-channel removed); `c0,c4,c5,c6` to be added.

---

## 5. Implementation roadmap (port-based)

| Phase | Deliverable | Acceptance |
|---|---|---|
| **P0 — done** | `core/` mechanism cores (SGT gate, ADM scheduler), instrumentation, pricing, Mock, unit tests | `pytest` green |
| **P1 — port substrate** | Port `memory_layer.py` / `tame/agent.py` / loaders / `utils.py` into `costrag/`; RAPTOR as external dep; split `LLMController` into instrumented `*_client.py`; minimal wiring to run | **Baselines reproduced**: LoCoMo F1 ≈ 22, NarrativeQA ROUGE-1 ≈ 18.3 |
| **P2 — instrument** | Wrap every ported LLM call in instrumented `LLMClient` + `stage_tag`; run baselines | Per-stage absolute tokens / $ decomposition table for C0/C1/C3 |
| **P3 — E1** | Re-implement 2-channel `min(s_sem,s_kw)`; run keyword-channel ablation `sem` vs `sem+kw` | E1 table (confirmatory; design committed to 2ch) |
| **P4 — SGT** | Apply R-1 to `gate.calibrate`; insert gate into ported controller loop; shadow-planner logging | E2; F2 / F6 evaluated |
| **P5 — ADM** | Lazy A-MEM link judge via `lifecycle.on_read_depth`; informativeness gating as separate sub-mechanism | E3; F3a (cost) / F3b evaluated; cumulative-cost curve |
| **P6 — synthesis** | E4 cost decomposition; `reports.pareto_figure`; E6 Pareto; E7 cross-backbone; `prereg.verify` | Full E7 table from CLI; F1–F6 adjudicated |

**Critical path = P1.** Porting the substrate unblocks everything and reproduces the
baselines in one step. The SGT/ADM cores (P0) are done but cannot run until P1 lands.

---

## 6. Build & run

```bash
cd /Users/george/Code/cikm2026/costrag
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest tests/test_e2e_smoke.py -v          # smoke test (Mock LLM)
costrag analyze --log <run>.jsonl --by stage   # works today
```

---

## 7. Immediate next actions (P1)

1. Port `memory_layer.py` → `index/memory.py` (+ instrumentation, lazy-link hooks, no evolution).
2. Split `LLMController` → `backends/deepseek_client.py` + `embedder.py` (≥1 real backend).
3. Port `tame/agent.py` → `controller/`; remove the `if False else` dead code.
4. Port `load_dataset.py` → `data/*_loader.py`.
5. Wrap external RAPTOR in `index/tree.py`; re-implement `retriever.py` 2-channel cascade.
6. Trim `core/`: drop answerability fields/paths in `types.py`, `score.py`, `lifecycle.py`; apply R-1 to `gate.py`.
7. Reproduce LoCoMo F1 ≈ 22 and NarrativeQA ROUGE-1 ≈ 18.3 → P1 done.
