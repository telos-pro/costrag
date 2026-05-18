# CostRAG — Evaluation Architecture

> Complete specification of the evaluation subsystem. The research-side protocol
> decisions also appear in `DESIGN.md` §7; this file is the authoritative spec for
> *how evaluation is built and run*.
>
> Reference: A-MEM's evaluation (`references/A-mem/utils.py` + `test_advanced_robust.py`)
> is the cleanest of the three baseline repos — but its metric code is scattered across
> files. CostRAG consolidates it into one architecture.

---

## 1. Goals & principles

1. **One harness, all systems.** The same harness evaluates CostRAG (conditions C0–C7)
   *and* the three academic baselines (A-MEM, MemGPT, MemoryBank) under **one protocol**.
2. **One cost accounting for everyone.** Every system's LLM/embedding calls are routed
   through CostRAG's instrumented `LLMClient`, so **absolute tokens and $ are reported for
   the baselines too** — this is what makes the absolute-$ comparison sound.
3. **No imported numbers.** No score is taken from another paper or a product blog. Every
   number in the paper comes from a run we executed.
4. **Decoupled run vs. analysis.** A run emits JSONL (per-question results + token log);
   all tables/figures are pure post-processing — re-pricing or re-judging never re-runs the
   pipeline.

---

## 2. The system-agnostic adapter (the crux)

Every system under test is wrapped in an adapter exposing **one interface**. The runner is
identical for all systems; only the adapter differs.

```python
# eval/adapters/base.py
class MemorySystemAdapter(Protocol):
    name: str                       # "costrag-c7", "amem", "memgpt", "memorybank"

    def __init__(self, llm: LLMClient, embedder: Embedder, config: dict): ...
        # the instrumented llm/embedder are INJECTED — the adapter must route
        # every model call through them, or cost accounting is not comparable.

    def reset(self) -> None: ...                       # clear memory between conversations
    def ingest(self, conv: Conversation) -> None: ...   # build memory; cost tagged write/build
    def answer(self, q: str, category: int) -> AnswerResult: ...  # retrieve + generate
```

`AnswerResult = {answer: str, retrieved_ids: list, rounds: int, meta: dict}`.

**Adapters:**

| Adapter | Wraps | Notes |
|---|---|---|
| `CostRAGAdapter` | a C0–C7 config of CostRAG | native — already instrumented |
| `AMemAdapter` | `references/A-mem` `AgenticMemorySystem` | native ingest/retrieve API; inject our `LLMClient` |
| `MemGPTAdapter` | `references/MemGPT` `Agent` | needs a QA wrapper (MemGPT is chat-centric) |
| `MemoryBankAdapter` | `references/MemoryBank` `LocalMemoryRetrieval` | needs a LoCoMo→MemoryBank format converter |

**Routing baseline LLM calls through our client** is the one real integration cost of a
fair comparison. Per baseline (§11): A-MEM exposes a configurable controller (clean
injection); MemGPT and MemoryBank call SDKs directly and need a logging shim / monkeypatch
at the SDK entry point.

---

## 3. Pipeline: Ingest → Retrieve → Answer → Judge

Four stages, run identically for every adapter:

1. **Ingest** — `adapter.ingest(conv)` builds the system's memory from the dialogue.
   Cost tagged `write` / `build`.
2. **Retrieve + Answer** — `adapter.answer(q, cat)`; retrieval is internal to the adapter.
   Cost tagged `retrieval` / `planner` / `generator`.
3. **Judge** — a fixed judge LLM scores the predicted answer against the gold answer →
   binary correct/incorrect. Deterministic metrics (token-F1, ROUGE-L) computed in parallel.
4. **Record** — one JSONL row per question; the token log accumulates separately.

---

## 4. Metrics — `eval/metrics.py`

> For the authoritative definition of every metric reported in the result
> tables (judge accuracy, token-F1, ROUGE, cost, `LLM Latency/Q`), see
> **`METRICS.md`**. This section covers only the module layout.

Consolidates A-MEM's `utils.py` (the reference implementation) into one module. Absorbs the
existing `costrag/data/eval.py` (which already has token-F1 / EM / ROUGE-L).

| Class | Metrics | Use |
|---|---|---|
| Deterministic | token-F1, exact-match, ROUGE-1/2/L, BLEU-1..4 | all datasets; LoCoMo secondary |
| Semantic (optional) | BERTScore, SBERT-cosine | sensitivity appendix only |
| LLM-judge | judge accuracy (§5) | **LoCoMo primary** |

**Per-dataset metric assignment:**

| Dataset | Primary | Secondary |
|---|---|---|
| LoCoMo | LLM-judge accuracy, per-category (5 categories) | token-F1 |
| NarrativeQA | ROUGE-L | token-F1 |
| QASPER | token-F1 | ROUGE-L |
| QuALITY | accuracy (exact-match on the chosen option) | — |

---

## 5. LLM judge — `eval/judge.py`

```python
def judge_correct(question, gold_answers, prediction, judge: LLMClient) -> JudgeVerdict
# JudgeVerdict = {correct: bool, reason: str}
```

**Protocol (pre-registered):**

- **Fixed judge model**, held constant across every system, dataset, and run. Pre-registered
  in the run config. Recommendation: **`gpt-4o`** (community-standard LoCoMo judge) — *decision
  point, confirm before P3*.
- **Anti-self-preference**: the judge model MUST differ from the system-under-test's generator
  model. The runner asserts this and refuses to run otherwise.
- **Determinism**: judge temperature 0 where supported (a reasoning judge such as `gpt-5`
  runs at its fixed default); verdicts cached, keyed by `hash(judge_model, question, gold,
  pred)`, so re-runs and re-analysis never re-call the judge.
- **Category 5 (adversarial)**: LoCoMo's adversarial questions carry a **false premise** —
  they attribute one speaker's experience to another (verified against the `evidence`
  turns). The correct response is to recognise the premise as unsupported, so the **gold is
  `"Not mentioned in the conversation"`**; the dataset's `adversarial_answer` is the
  *distractor*. Following the LoCoMo paper (and A-MEM's `test_advanced.py`), cat-5 questions
  use a **2-choice protocol**: the system selects between `"Not mentioned in the
  conversation"` and `adversarial_answer` (order shuffled per `qa_id`). cat-5 judge accuracy
  is therefore an **adversarial-robustness** metric — how often a system resists the trap.
  See `costrag/eval/cat5.py`. (cat 1–4 are open-ended QA, judged against their gold.)
- **Judge cost is an evaluation expense, not a system cost.** Judge calls are logged with
  `stage=judge` and **excluded** from every system's `$ / query`; judge $ is reported once,
  separately.
- **Judge sensitivity (single-judge robustness check).** Because the headline metric rests on
  one fixed judge, `costrag/experiments/judge_sensitivity.py` re-judges an answered run with a
  **second** judge model and reports inter-judge agreement (raw + Cohen's κ, overall and
  per-category), the method ranking under each judge, and the `ours − best baseline` gap under
  each judge with a paired bootstrap CI. The headline claim is *judge-robust* iff the gap stays
  significantly positive under both judges. Re-judges only — never re-runs the pipeline, never
  mutates result files. See `METRICS.md §1a`.

---

## 6. Cost accounting in eval — `eval/cost.py`

Reuses `core/budget.py`. From a run's token log it produces, per system:

- `tokens / query`, `$ / query` (stage-weighted, judge excluded)
- `$ / resolved` = total system $ ÷ number of LLM-judge-correct answers
- per-stage breakdown (`write` / `build` / `retrieval` / `planner` / `generator`)

Because baselines are instrumented through the same client, these are directly comparable.

---

## 7. Runner — `eval/runner.py`

- Loops `dataset × system(adapter) × backbone`.
- Per `(system, conversation)`: **ingest once**, then cache the built memory state to disk
  (key = `system + conversation + config-hash`); re-runs skip ingest. (A-MEM already does
  this — reuse the idea.)
- Per question: `answer` → `judge` → append a per-question JSONL row.
- Emits two files per run: `results/<run>.jsonl` (per-question) and `usage/<run>.jsonl`
  (the token log).
- Flags: `--predict-only` (stop after answer), `--judge-only` (re-judge existing results),
  `--resume` (checkpoint), mirroring a standard harness.

---

## 8. Reporting — `eval/report.py`

Pure post-processing over the JSONL files (no re-run):

- **Main table** (DESIGN §7.6): system × {quality, tokens/q, $/q, $/resolved, planner_calls,
  latency}. On LoCoMo the three baseline rows appear above the C0–C7 ladder.
- **Per-category LoCoMo breakdown** (5 categories).
- **3-axis Pareto** (E6): quality vs `$/query` vs tokens.
- **Cost decomposition** (E4): per-stage tokens × $.

---

## 9. Module layout — `costrag/eval/`

```
costrag/eval/
├── adapters/
│   ├── base.py            # MemorySystemAdapter protocol; Conversation / AnswerResult types
│   ├── costrag.py         # wraps CostRAG C0–C7
│   ├── amem.py            # wraps references/A-mem
│   ├── memgpt.py          # wraps references/MemGPT  (+ QA wrapper)
│   └── memorybank.py      # wraps references/MemoryBank (+ LoCoMo converter, isolated deps)
├── metrics.py             # deterministic + semantic metrics (consolidated from A-MEM utils.py)
├── judge.py               # fixed-model LLM judge; cached; temp 0
├── cost.py                # token log → $/query, $/resolved, per-stage
├── runner.py              # Ingest→Retrieve→Answer→Judge loop; ingest caching; resume
└── report.py              # main tables + per-category + Pareto
```

This **supersedes** the scattered `costrag/data/eval.py` (metrics move into `eval/metrics.py`)
and turns the `experiments/` E1–E7 scripts into thin configs over `runner.py`.

---

## 10. Baseline adapter integration notes (from the `references/` survey)

| Baseline | Native ingest / retrieve | Integration cost | Specific work |
|---|---|---|---|
| **A-MEM** | `add_note()` / `find_related_memories()` | **low** | controller is configurable — inject our `LLMClient`; embedding is `all-MiniLM-L6-v2` |
| **MemGPT** | `archival_memory_insert()` / `archival_memory_search()`; `step()` | **medium** | chat-centric, no QA mode — adapter feeds the dialogue as archival inserts, asks the question via `step()`, parses the final answer; uses an old OpenAI SDK → monkeypatch the call site to a logging shim |
| **MemoryBank** | `init_memory_vector_store()` / `search_memory()` | **high** | old pinned deps (langchain 0.0.146, llama-index 0.5, openai 0.27), Chinese-oriented, data format ≠ LoCoMo — needs a LoCoMo→memory-JSON converter and an isolated sub-environment (separate venv invoked as a subprocess); keep its Ebbinghaus forgetting at default |

Build order: A-MEM and CostRAG adapters first (low cost, unblock the main comparison);
MemGPT and MemoryBank adapters are heavier and scheduled later (skeleton P5–P6).

---

## 11. Protocol decisions (pre-registered)

| Decision | Value | Status |
|---|---|---|
| LoCoMo split | full `locomo10` QA set, per-category | fixed |
| LoCoMo primary metric | LLM-judge accuracy | fixed |
| LoCoMo secondary metric | token-F1 (reproduces prior protocol) | fixed |
| Judge model | `gpt-4o`, temp 0, cached, ≠ system generator | **confirm before P3** |
| Long-doc metrics | ROUGE-L (NarrativeQA), token-F1 (QASPER), accuracy (QuALITY) | fixed |
| Cost accounting | every system through one instrumented `LLMClient`; judge $ separate | fixed |
| Comparison group | A-MEM, MemGPT, MemoryBank + CostRAG C0–C7 | fixed |
| Excluded | Mem0, MemMachine, Zep, Letta (commercial, non-peer-reviewed) | fixed |

---

## 12. Where this slots into the roadmap (`skeleton.md`)

- **P2–P3**: `metrics.py` + `judge.py` + `cost.py` + `runner.py` + `CostRAGAdapter` +
  `AMemAdapter` → enough to run **CostRAG vs. A-MEM** end-to-end under one protocol.
- **P5–P6**: `MemGPTAdapter` and `MemoryBankAdapter` (the heavier integrations) → completes
  the three-baseline comparison for the main table.
