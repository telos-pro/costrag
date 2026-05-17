# CostRAG: Cost-Stratified RAG for Long-Form Question Answering

> **Paper title**: *Cost-Stratified RAG: Free-Signal Gating and Demand-Driven Materialization for Long-Form Question Answering*
> **Submission target**: CIKM 2026 Long Research Paper
> **Status**: Design v0.4 — see §0 Changelog. Two-channel `min(s_sem, s_kw)` system; SGT + ADM. Architecture in `skeleton.md`; evaluation in `EVAL.md`.

---

## 0. Changelog

**v0.4** — Gate–ranker contract made explicit:

- Retrieval *ranking* is **PR-RRF** (Peak-Ratio Reciprocal Rank Fusion of the semantic and keyword channels), not score-level min-fusion. Min-fusion is retained strictly as the SGT gate's per-candidate **magnitude** signal (§3.1, §3.5).
- **Gate–ranker口径 fix.** The gate now consumes the frontier `C_t` *in the retriever's PR-RRF rank order* and never re-orders it: ordering is the retriever's job, magnitude-thresholding is the gate's. R2 evaluates the PR-RRF frontier top-k — the candidates the controller actually answers from — instead of a separate min-fusion re-sort, which previously made the gate's "top-k" diverge from the controller's frontier (§3.3, §3.5).

**v0.3** — Comparison set and evaluation:

- Commercial memory products (Mem0, MemMachine, Zep, Letta) are **removed as comparators** — their results are self-reported on company blogs, in non-peer-reviewed venues, under inconsistent protocols. They are not cited for numbers.
- The external comparison group is fixed to three **academic** memory systems re-run under one protocol: **A-MEM, MemGPT, MemoryBank** (code under `references/`).
- A unified evaluation architecture is specified in `EVAL.md`; LoCoMo's primary metric is **LLM-judge accuracy**, with token-F1 as a reproducible secondary metric.

**v0.2** — Dropped the answerability channel; CostRAG is now a **two-channel** `min(s_sem, s_kw)` system:

- The prior tri-channel implementation was unreliable; the channel is removed by decision, not by ablation outcome.
- ADM loses its question-generation target and is now a **memory-side-only** mechanism (lazy A-MEM link judgment); the long-document scenario gets SGT only (§4.2).
- The SGT↔ADM proxy-scoring interaction (former review fix R-2) no longer exists — the two mechanisms are cleanly decoupled (§5).
- E1 is demoted from a decision experiment to a confirmatory keyword-channel ablation (§7.2); former condition C2 (3-channel) removed (§7.4).
- F3a becomes a pure cost prediction (deferral is quality-equivalent by construction); F1 reframed (§7.5).

**v0.1** — Applied four design fixes from the design-gap analysis and a logical-rigor review:

- **A1**: A-MEM *memory evolution* is explicitly scoped out of both baseline and treatment (§4.4). The A-MEM baseline is defined as *links + metadata, no evolution*.
- **A2**: Prediction F3 is split into **F3a** (ADM link deferral, ≥ 40% write-side reduction) and **F3b** (ADM + informativeness gating, ≥ 60%) (§4.7, §7.5).
- **A3**: ADM's novelty is reframed as *access-frequency amortization*, not *laziness*; explicit positioning vs. LazyGraphRAG (§4.1).
- **A4**: Gate–planner agreement is promoted from an edge case to a core measured quantity with its own prediction F6 (§3.6, §3.7, §7.5).
- **Review fix R-1**: SGT thresholds are calibrated from the size-N retrieval shortlist, not the size-K frontier C_0 — the former made rules R2/R3 structurally unreachable (§3.4).
- **Review fix R-2**: Corrected the stated direction of ADM's cold-start effect on SGT (§5).

## 1. Project metadata

| Field | Value |
|---|---|
| **Paper title** | Cost-Stratified RAG: Free-Signal Gating and Demand-Driven Materialization for Long-Form Question Answering |
| **System name** | CostRAG |
| **Scope** | Long-document QA (NarrativeQA, QASPER, QuALITY) + Long-conversation QA (LoCoMo) |
| **Two core mechanisms** | **SGT** (Score-Gated Termination) and **ADM** (Access-Driven Materialization) |
| **Headline principle** | Free-signal gating: every expensive LLM call should be gated by a cheap signal already produced by the pipeline |
| **Cost metric** | Absolute `$ / resolved query` under a stage-stratified pricing model, alongside absolute tokens (no ratio-based reporting) |

---

## 2. Motivation

### 2.1 The cost gap in 2026

In 2026, LLM API pricing spans two orders of magnitude:

| Tier | Representatives | $ / 1M input | $ / 1M output |
|---|---|---|---|
| Frontier reasoning | GPT-5 Pro, Claude Opus 4.6 | $5–30 | $25–75 |
| Frontier balanced | Claude Sonnet 4.6, GPT-5 | $2–3 | $12–15 |
| Budget hosted | DeepSeek V3.2, GPT-4o-mini | $0.14–0.15 | $0.28–0.60 |
| Open-source hosted | Llama 4 via Together/Groq | $0.04–0.50 | $0.10–1.00 |
| Free / rate-limited | DeepSeek R1, Llama 3.3 via OpenRouter | $0 | $0 |

A single token in a frontier reasoning model costs **up to 150×** more than the same token in a free open-source model. This means "**total tokens**" as a cost metric is **fundamentally misleading**: a pipeline that uses 100K tokens on free models is dramatically cheaper than one that uses 10K tokens on a frontier model, but token-count reporting cannot distinguish the two.

### 2.2 Why "cost-stratified" is the right framing

In a real RAG pipeline, different *stages* have very different model requirements:

| Stage | Capability needed | Appropriate tier |
|---|---|---|
| Cluster summarization (build) | Compression of factual content | Budget |
| Keyword extraction | None (statistical) | None / Free |
| Metadata extraction | Light structured generation | Budget |
| Link/relation judgment | Light classification | Budget |
| **Planner** (action selection) | **Decision-making, reasoning** | **Balanced or Frontier** |
| **Generator** (final answer) | **Synthesis, reasoning** | **Balanced or Frontier** |

The implication is asymmetric: **two stages (planner, generator) dominate $ cost**, even though they account for a minority of token volume. Therefore:

- Mechanisms that reduce *write-side* LLM calls (cheap stages) yield large **token** savings but modest **$** savings.
- Mechanisms that reduce *read-side* expensive LLM calls (planner, generator) yield modest token savings but large **$** savings.

This asymmetry is not visible in any prior RAG/memory paper, which all report token ratios or aggregate token counts. **CostRAG's first contribution is methodological**: report `$ per resolved query` as a first-class metric, alongside absolute tokens.

### 2.3 What's missing in existing work

| System class | Cost reporting style | Limitation |
|---|---|---|
| Academic memory systems (A-MEM, MemGPT, MemoryBank) | Quality metrics only; no token or $ accounting | Not comparable on cost without re-running under one protocol |
| LazyGraphRAG | "0.1% of GraphRAG indexing cost" (ratio) | Indexing-only ratio; ignores per-query cost |
| RAPTOR / Hybrid RAPTOR (prior work) | Build-time seconds | No per-query token or $ reporting |

**No existing paper reports `$ / resolved query` with per-stage model assignment**. CostRAG fills this methodological gap and uses it to expose the asymmetric value of write-side vs. read-side mechanisms.

**On commercial systems.** Mem0, MemMachine, Zep and similar products report large *ratio* reductions ("3–4×", "80% fewer tokens") on company blogs, under inconsistent and non-peer-reviewed protocols. CostRAG **does not cite or tabulate these numbers**. Instead it re-runs three academic memory systems under one protocol and one cost-accounting scheme (§7.3, `EVAL.md`) — the only basis on which an absolute-$ comparison can be sound.

### 2.4 Two mechanisms that operationalize the principle

Both mechanisms share a single design principle:

> **Every expensive LLM call should be gated by a cheap signal that the pipeline has already produced.**

- **SGT** gates the read-side *planner* LLM call by the two-channel min-fusion score distribution (a signal produced by retrieval anyway).
- **ADM** gates the write-side *metadata/link* LLM calls by the actual retrieval access pattern (a signal produced by querying anyway).

The signals are free — they are byproducts of computations the system performs regardless. The mechanisms simply *re-use* them as gates.

---

## 3. Core mechanism 1: Score-Gated Termination (SGT)

### 3.1 The free signal

The **two-channel** scores `s_sem` (semantic similarity) and `s_kw` (keyword/BM25 overlap) — both LLM-free at query time — are computed for every candidate during retrieval. Retrieval *ranking* fuses them with **PR-RRF** (§3.5); the per-candidate min-fusion magnitude `s(q, v) = min(s_sem, s_kw)` is a free byproduct of those same two channels. SGT gives this magnitude a **second job**: indicating whether the controller's next action is obvious without invoking the planner LLM. The gate consumes magnitudes only — it never re-derives the candidate ordering, which is PR-RRF's (§3.5).

> **Channel decision.** Earlier drafts used a third *answerability* channel (`s_ans`, from LLM-generated hypothetical questions). CostRAG drops it: the prior implementation was unreliable, and the literature (Weller et al. 2024) predicts expansion channels do not help strong retrievers. The retrieval index is two-channel throughout; E1 (§7.2) reports the keyword channel's contribution as a confirmatory ablation.

### 3.2 When to operate

Inside the test-time controller's main loop, before each planner LLM call.

```
For t = 1..L_max:
    gate = ScoreGate.decide(C_t, history, thresholds)
    if gate.decisive:
        a_t = gate.action            # no planner call, ~0 tokens
    else:
        a_t = planner_llm(state)     # full planner call, ~1–3k tokens
    execute a_t; update state
```

### 3.3 The five gate rules

Evaluated in priority order. First match wins.

| Rule | Condition | Action | Reason |
|---|---|---|---|
| **R1** | `X = ∅ ∧ t = 1` | `READ_BREADTH` | Cold start; cannot answer yet |
| **R2** | every candidate in the **PR-RRF frontier top-k** has min-fusion `≥ θ_high`, AND ≥ 80% of that top-k agree on which of the two channels is the binding (lower) one | `FINAL_ANSWER` (if `X ≠ ∅`) | Evidence saturation |
| **R3** | `s_max < θ_low` | First time: `READ_BREADTH`. Second consecutive time: `ABSTAIN` | Retrieval failure |
| **R4** | Last action was `READ_BREADTH` AND new candidates exist with score `≥ θ_high` | `READ_DEPTH` | Forced depth on fresh high-quality candidates |
| **R5** | None of above | `decisive=False` → fall through to planner | Ambiguous middle |

R1, R3, R4 are deterministic safety rules (mostly already in the existing controller); R2 is the new saturation rule unique to CostRAG. R5 falls through, preserving the controller's full reactivity in genuinely ambiguous states.

R2 evaluates the frontier **in PR-RRF rank order** — the exact top-k the controller carries and answers from — and takes its first `k` entries as-is. It does *not* re-sort candidates by min-fusion; doing so would let the gate's "top-k" diverge from the controller's frontier (see the gate–ranker contract, §3.5).

### 3.4 Threshold calibration

Both `θ_high` and `θ_low` are computed **per-query** from the distribution of min-fusion scores over the **size-N retrieval shortlist `S`** produced by HybridBootstrap (N ≈ 100) — *not* from the size-K frontier `C_0` (K ≈ 10):

```
μ_S = mean(s(q, v) for v in S)
σ_S = std(s(q, v) for v in S)
θ_high(q) = μ_S + α · σ_S
θ_low(q)  = μ_S - α · σ_S
```

**Why the shortlist, not the frontier (review fix R-1).** If `θ` were calibrated from `C_0` itself, the rules would be structurally unreachable: `C_0` is the *top-K* of the shortlist, so its k-th score is near the **minimum** of the set used to compute `μ`/`σ`, and its max is the set maximum. Requiring `s*[k-th] ≥ μ_{C_0} + α·σ_{C_0}` (R2) or `s_max < μ_{C_0} − α·σ_{C_0}` (R3) is then nearly impossible by construction. The size-N shortlist spans the full relevance tail, so the frontier naturally sits in its upper region and the saturation/failure rules become reachable and meaningful.

`α` is the **single new hyperparameter** introduced by SGT. Default `α = 1.5`. Because min-fusion scores are a minimum of channels and therefore left-skewed (not normal), `α·σ` is treated as a *quantile-like* band rather than a Gaussian tail; E2 also reports a variant using empirical 10th/90th percentiles of `S` to remove the implicit normality assumption.

The per-query design avoids per-corpus tuning: thresholds adapt to the difficulty distribution of each query's shortlist.

### 3.5 Gate–ranker contract

Retrieval ranking and gate decisions are **two different jobs over the same two channels**, and CostRAG keeps them strictly separated:

| Concern | Owner | Signal |
|---|---|---|
| **Ordering** the candidate frontier | the retriever | **PR-RRF** — Peak-Ratio Reciprocal Rank Fusion of the per-channel ranked lists. Rank-based, so it is robust to the incommensurate score scales of cosine similarity and BM25; each channel's vote weight is set by the peakedness of its own score distribution. |
| **Thresholding** a candidate's quality | the gate | **min-fusion magnitude** `min(s_sem, s_kw)` of the per-query min-max-normalized channel scores, against `θ_high` / `θ_low`. |

The contract between them: **the gate receives the frontier `C_t` already in PR-RRF rank order and never re-orders it.** It reads each candidate's min-fusion magnitude for its threshold rules (R2/R3/R4), but the *identity and order* of the top-k are the retriever's. This matters because the controller answers from, and follows links from, the PR-RRF top-k; if the gate re-sorted `C_t` by min-fusion, R2's "saturated top-k" could be a different set of candidates than the ones the controller actually carries forward — a口径 (frame-of-reference) mismatch. R2 therefore evaluates `C_t[:k]` in the order received.

Why min-fusion is *not* used for ordering: a rank-fusion (PR-RRF) is scale-free and handles the BM25-vs-cosine scale gap that score-level min-fusion cannot. Why PR-RRF scores are *not* used for the gate: an RRF score is `Σ w / (k0 + rank)` — determined by rank position, not by absolute quality, so it carries no magnitude signal for `θ` thresholding. Each mechanism uses the signal it needs; neither borrows the other's.

### 3.6 Properties

| Property | Justification |
|---|---|
| **Strictly cost-reducing** | SGT never *adds* an LLM call: a decisive gate replaces a planner call with score arithmetic, and `decisive=False` falls back to the original planner. Token/$ cost is monotonically non-increasing. |
| **Quality is conditional, not guaranteed** | When `decisive=True`, SGT *overrides* the planner. This is **not** a strict quality improvement: a wrong decisive decision is worse than the original system. Quality preservation holds only insofar as decisive rules agree with the planner — which is why gate–planner agreement is a *core* measured quantity (§3.7, prediction F6), not an edge case. |
| **Free signal** | All inputs (min-scores, channel agreement) are already computed for ranking. |
| **Backbone-independent** | Gate uses only score arithmetic. No LLM needed for gating itself. |
| **Cost-saving asymmetric** | Each skipped planner call saves a balanced-tier LLM invocation (~$0.005–0.02 per call). |
| **Audit trail** | Each gate decision logged with rule ID for trace analysis. |

### 3.7 Gate–planner agreement (core validation, not an edge case)

SGT's quality safety rests entirely on one empirical claim: **a decisive gate decision is, on average, at least as good as the planner's decision in the same state.** This is promoted to a first-class validation:

- During every run, *both* the gate decision and the planner decision are recorded for **all** rounds — including rounds where the gate is decisive, by *shadow-invoking* the planner on a held-out sample of decisive rounds (logged, not executed, so it does not affect the trajectory).
- The headline diagnostic is **per-rule agreement rate**: for each of R2/R3/R4, the fraction of rounds where the planner, if consulted, would have chosen the same action.
- Prediction **F6** (§7.5) commits a threshold: a rule whose agreement falls below 80% on ≥ 2/3 datasets is reported as a *failed* rule and excluded from the recommended configuration.

This is the SGT counterpart to CRAG's *trained* retrieval evaluator: prior work trained a model precisely at this decision point because raw retrieval scores are not obviously calibrated as a confidence signal. SGT's bet is that per-query-calibrated min-fusion is calibrated *enough*; §3.7 is the experiment that adjudicates that bet.

**Other edge cases.**

- **Stale scores after `READ_BREADTH`**: scores must be recomputed; this is a cheap embedding-similarity op, no LLM cost.
- **Multi-evidence requirement**: use `s*` (k-th score) rather than `s_max`, so saturation requires k pieces of consistent evidence.

---

## 4. Core mechanism 2: Access-Driven Materialization (ADM)

### 4.1 The free signal

Retrieval access patterns (which nodes are looked up, how often) and controller actions (which nodes get followed via `READ_DEPTH`) are both signals the system produces during normal operation. ADM gives them a second job: **triggering expensive metadata/link LLM materialization only for nodes that demonstrate value through actual access**.

**Positioning: amortization, not laziness (design fix A3).** Deferring LLM work to query time is not itself novel — LazyGraphRAG already defers *all* index-time LLM calls and pays them, under a budget, at query time. The distinction ADM must own is **cross-query amortization**: LazyGraphRAG's deferred relevance tests are query-specific and recomputed per query, whereas ADM materializes a node *once* (on the `k_mat`-th access) and **caches the result for the session**, so cost is paid in proportion to a node's *access frequency* rather than its existence or its per-query relevance. The novelty claim is therefore *defer-and-cache*: a note's link judge is paid at most once — on first depth-follow — and reused for the rest of the session, distinct from LazyGraphRAG's defer-and-*recompute*. The paper must state the claim as caching, not as "laziness".

### 4.2 Scope: ADM is a memory-side mechanism

CostRAG uses a **two-channel** retrieval index — `min(s_sem, s_kw)`, with the answerability channel dropped (§3.1, §7.2). Neither channel needs a query-time LLM call, so the only remaining O(N) LLM cost worth deferring is **A-MEM's per-turn link-relation judgment**. ADM therefore operates **only on the long-conversation (memory) scenario**. The long-document (RAPTOR tree) scenario has no per-node LLM cost beyond cluster summarization, which is intrinsic to node creation and cannot be deferred. Stated honestly: **SGT applies to both scenarios; ADM applies to the memory scenario.**

### 4.3 Node state machine

Every memory note has a lifecycle:

```
LIGHTWEIGHT  ──(first READ_DEPTH selection)──►  MATERIALIZED ──► (cached for the session)
```

A **LIGHTWEIGHT** note carries the cheap fields, all produced without an LLM:
- `text`, `time`, `embedding`, `keywords`
- `cosine_candidates` — link candidates from a cheap embedding lookup
- `state = LIGHTWEIGHT`

One expensive field is `None` until materialization:
- `links` — link-relation types, the output of the A-MEM link judge

### 4.4 Trigger condition

A note's `links` materialize when the controller **first selects the note as a `READ_DEPTH` source** (`k_link = 1`). Depth selection is a strong signal — the controller has already judged the note worth following — so a single occurrence justifies paying the LLM link judge. ADM has exactly **one trigger and one threshold**; the weaker multi-hit shortlist trigger of earlier drafts existed only for the now-removed answerability channel.

### 4.5 What's eliminated from the write path

**Write path (per memory turn)** — before vs. after ADM:

| Operation | Before (eager A-MEM) | After (ADM) |
|---|---|---|
| Compute embedding | ✓ | ✓ |
| Extract keywords | ✓ | ✓ |
| Cosine top-k link candidates | ✓ | ✓ |
| **LLM metadata extraction** | ✓ | ✓ (or skipped if low-info turn — see §4.7) |
| **LLM link-relation judge** | ✓ (every turn) | ✗ (deferred to first `READ_DEPTH` access) |

ADM eliminates the per-turn link judge from the write path. It may still run at query time, but only for notes the controller actually depth-follows. Because the link judge is paid lazily and synchronously *exactly when its output is needed*, deferral is **quality-equivalent to eager A-MEM by construction** — modulo the link-candidate set being frozen at write time (the cosine lookup is eager; only the relation-type judgment is deferred). F3a is therefore a pure cost prediction (§7.5).

**A-MEM memory evolution is scoped out (design fix A1).** A-MEM's full write path additionally performs *memory evolution*: when a new note is linked to existing neighbours, an LLM revises those neighbours' contextual descriptions and tags. CostRAG **excludes memory evolution from both the baseline and the ADM treatment.** The A-MEM baseline is therefore defined precisely as *per-turn metadata extraction + eager link judgment, no evolution*. Rationale: evolution mutates already-written notes, which (a) makes per-turn cost non-stationary and hard to attribute, and (b) would entangle a *retrieval-quality* change with ADM's *cost* change, breaking the ablation's internal validity. Excluding it symmetrically from both arms keeps ADM a pure cost intervention. Re-introducing evolution as a composable quality mechanism is listed in §9 Future Work.

### 4.6 Depth-path with lazy link materialization

```
on READ_DEPTH selecting note v:
    if v.links is None:
        with stage_tag("link_judge"):
            v.links = LLM.judge_links(v.text, v.cosine_candidates)
    follow_links(v.links)
```

A note's link relations are only judged when the controller has decided the note is worth depth-following. This is the highest-precision use of the LLM judge — no waste on never-accessed notes.

### 4.7 Informativeness gating (separately-ablated sub-mechanism)

For LoCoMo and similar conversational corpora, many turns are low-information (greetings, acknowledgments). A cheap classifier (embedding norm + length heuristics) can gate the LLM metadata extraction:

```
on turn(text, time):
    if informativeness_score(text) < θ_skip:
        store as ultra-lightweight: (text, time, embedding) only
    else:
        full pipeline up to LIGHTWEIGHT state
```

**Why this matters for the write-side prediction (design fix A2).** ADM *proper* defers only the link judge; metadata extraction stays eager (§4.4) because keywords feed the `s_kw` channel. Deferring the link judge alone removes roughly the link-judge share of write-side LLM tokens — on the order of **40%**, not 60%. The additional reduction to ≥ 60% comes *only* when informativeness gating also suppresses metadata extraction on low-information turns. The write-side prediction is therefore split: **F3a** scores ADM-proper (link deferral) and **F3b** scores ADM + informativeness gating (§7.5). Informativeness gating is reported as a distinct sub-mechanism with its own ablation row; it is *not* folded silently into ADM.

### 4.8 Edge cases

- **No cold-start *quality* degradation**: because the link judge materializes synchronously on first `READ_DEPTH`, retrieval/answer quality is unaffected by ADM (§4.5). What accumulates over queries is *cost* — early queries pay more materializations. The required experiment figure is therefore a **cumulative-cost vs. query-index curve**, not an F1 warm-up curve.
- **Adversarial probing**: malicious queries could repeatedly trigger materialization of cold notes. Out of scope for the paper; production deployment would use a background hot-detection daemon.
- **Persistence**: materialized `links` must be persisted across process restarts.
- **Concurrency**: single-flight pattern on `materialize()` to avoid duplicate LLM calls under concurrent queries.

---

## 5. Composition of SGT and ADM

The two mechanisms operate on different sides of the pipeline and, with the answerability channel removed, share **no score-mediated coupling**:

| Side | Mechanism | Saves | $ impact |
|---|---|---|---|
| Read (both scenarios) | SGT | planner LLM calls | High (planner = balanced/frontier tier) |
| Write (memory scenario) | ADM | A-MEM link-judge LLM calls | Moderate (budget tier) |

**Clean decoupling (supersedes the earlier review fix R-2).** The two-channel index `min(s_sem, s_kw)` is fully eager — both channels are LLM-free at query time — so ADM never alters a retrieval score. SGT reads only those scores. Therefore ADM cannot shift SGT's gate decisions, and the cold-start proxy interaction that the earlier tri-channel design had to manage **no longer exists**. The only residual coupling is mechanical and benign: SGT's R4 may force a `READ_DEPTH` that in turn triggers a link materialization — a cost event, attributed cleanly by stage tags, with no quality interaction.

E5 still reports the joint ablation (C7 vs. C5, C6) to confirm cost additivity, but the design **no longer predicts a negative interaction**. The composition's strength is that it covers both cost sides under a single principle (free-signal gating) while remaining cleanly separable for ablation.

---

## 6. Cost accounting protocol

### 6.1 Stage decomposition

Every LLM/embedding call is tagged with one of the following stages:

| Stage tag | When it fires | Default tier |
|---|---|---|
| `summary` | Build-time cluster summarization | Budget |
| `keyword` | Build-time keyword extraction (no LLM if regex/BM25) | None |
| `metadata` | Write-time A-MEM metadata extraction | Budget |
| `link_judge` | Write-time (eager) OR `READ_DEPTH`-triggered (lazy) link relation judgment | Budget |
| `retrieval_*` | Embedding-only retrieval ops (no LLM) | None |
| `planner` | Test-time action selection | Balanced or Frontier |
| `generator` | Final answer generation | Balanced or Frontier |

### 6.2 Per-call record

Every call writes a JSONL record to `usage.log`:

```json
{
  "timestamp": 1715750400.123,
  "query_id": "locomo10_q42",
  "stage": "planner",
  "model": "claude-sonnet-4-6",
  "tier": "balanced",
  "tokens_in": 1850,
  "tokens_out": 320,
  "latency_ms": 1240.5,
  "mechanism_tags": ["SGT_fall_through_R5"]
}
```

`mechanism_tags` enables per-mechanism cost attribution (e.g., "this planner call happened because SGT did not fire").

### 6.3 The dollar cost formula

Total cost per query:

```
C(q) = Σ_{stage s} ( tokens_in_s × p_in_s + tokens_out_s × p_out_s )
```

where `p_in_s`, `p_out_s` come from `backends/pricing.py` based on the model assignment.

Aggregated to system level:

```
C_total = Σ_{q ∈ test set} C(q)
C_per_resolved = C_total / |{q : answer(q) is correct}|
```

`C_per_resolved` is the headline metric — it cannot be gamed by failing more queries (failure adds cost, denominator drops).

### 6.4 Reporting

For every method × dataset × backbone combination, report:

| Column | Description |
|---|---|
| F1 / EM / ROUGE-L | Quality metrics (as appropriate to dataset) |
| `tokens / query` | Absolute total tokens, all stages summed |
| `$ / query` | Absolute dollar cost, stage-weighted |
| `$ / resolved` | Dollar cost per correctly answered query |
| `planner_calls / query` | Direct attribution of SGT savings |
| `materializations / query` | Direct attribution of ADM activity |
| `latency_ms / query` | Wall-clock budget |

---

## 7. Experimental design

### 7.1 Seven research questions

| ID | Question | Experiment |
|---|---|---|
| RQ1 | Does the keyword channel improve retrieval over semantic-only, and at what build cost? | E1: Keyword-channel ablation |
| RQ2 | Does SGT reduce planner calls without quality loss, and do its decisive rules agree with the planner? | E2: SGT ablation + threshold sensitivity + gate–planner agreement |
| RQ3 | Does ADM reduce write-side LLM calls without quality loss? | E3: ADM ablation + cold-start curve |
| RQ4 | Under differential pricing, what are the real $-savings? | E4: Cost decomposition + price sensitivity |
| RQ5 | How do SGT and ADM compose? Any negative interaction? | E5: Joint ablation |
| RQ6 | What is the Pareto frontier in (F1, tokens, $)? | E6: 3-axis Pareto |
| RQ7 | How robust across backbones? | E7: Cross-backbone main table |

### 7.2 E1: Keyword-channel ablation

The answerability channel is **not** under test — CostRAG drops it by design (§3.1): the prior tri-channel implementation was unreliable, and Weller et al. (EACL 2024 Findings) predict LLM-generated expansion channels do not help strong retrievers (consistent with the prior Hybrid RAPTOR's QuALITY regression). E1 is therefore a **confirmatory** ablation that isolates the contribution of the *keyword* channel CostRAG does keep.

**Configurations** (run on NarrativeQA, QASPER, QuALITY):

| Config | Channels | Role |
|---|---|---|
| `sem` | semantic only (= RAPTOR baseline, condition C1) | Tree baseline |
| `sem+kw` | `min(sem, kw)` — CostRAG's two-channel index (condition C3) | Proposed index |

**Reporting**: retrieval F1 / ROUGE-L per dataset, alongside build time and per-query $. The keyword channel is LLM-free, so a positive `sem+kw − sem` gap comes at zero added query-time LLM cost — the design is committed regardless, and E1 quantifies the gain rather than gating a decision.

### 7.3 Datasets and backbones

**Datasets**:

| Name | Type | Sample size used | Notes |
|---|---|---|---|
| NarrativeQA | Open-ended narrative QA | Full / 1000 sampled | Long, dispersed evidence |
| QASPER | Scientific paper QA | Full / 500 sampled | Terminology-dense |
| QuALITY | Long-doc multi-choice | 200 sampled | Boundary case (multi-choice penalizes expansion) |
| LoCoMo (locomo10) | Long-conversation QA | full locomo10 QA set, per-category | Multi-hop / temporal / open-domain / single-hop / adversarial |

**External baselines** — three academic memory systems, re-run by us under this protocol and this cost accounting (code under `references/`):

| Baseline | Venue | Scenario | Role |
|---|---|---|---|
| A-MEM | Xu et al. 2025 (arXiv) | LoCoMo | Primary memory baseline; also CostRAG's substrate |
| MemGPT | Packer et al. 2023 | LoCoMo | Tiered-memory baseline (needs a QA adapter — see `EVAL.md`) |
| MemoryBank | Zhong et al., AAAI 2024 | LoCoMo | Forgetting-curve memory baseline (needs a LoCoMo adapter — see `EVAL.md`) |

All three are evaluated through the **same adapter interface and the same instrumented LLM client** as CostRAG, so absolute tokens and $ are reported for baselines too. Commercial products (Mem0, MemMachine, Zep) are excluded (§2.3).

**Metrics**: long-document datasets use ROUGE-L / token-F1 / accuracy (QuALITY). **LoCoMo's primary metric is LLM-judge accuracy** (a fixed judge model, comparable to community LoCoMo reports); **token-F1 is reported as a reproducible secondary metric** (matches the prior protocol). The full metric and judge protocol is in `EVAL.md`.

**Backbones** (cover three pricing tiers):

| Model | Tier | Use as |
|---|---|---|
| DeepSeek V3.2 | Budget | Generator/planner (low-cost regime) |
| Claude Sonnet 4.6 or MiMo-V2-Pro | Balanced | Default generator/planner |
| GPT-4o-mini | Budget-weak | Planner-robustness boundary case |

**Default stage→model assignment** (a key paper artifact):

```yaml
summary: deepseek-v3-2          # budget
keyword: null                   # no LLM
metadata: deepseek-v3-2         # budget
link_judge: deepseek-v3-2       # budget
planner: <row backbone>         # variable
generator: <row backbone>       # variable
```

### 7.4 Method conditions

7 configurations from baseline to full. The answerability/3-channel condition of earlier drafts (former C2) is removed; C-IDs are kept stable for traceability.

| ID | Configuration | Role |
|---|---|---|
| C0 | Flat dense baseline | Floor |
| C1 | RAPTOR (semantic only) | Tree baseline |
| **C3** | **Hybrid RAPTOR 2-channel `min(sem, kw)`** | **CostRAG retrieval index** |
| C4 | C3 + Controller-basic (no SGT, no ADM) | Controller baseline |
| C5 | C3 + Controller + SGT | Read-side mechanism only |
| C6 | C3 + Controller + ADM | Write-side mechanism only (memory scenario) |
| **C7** | **C3 + Controller + SGT + ADM** | **Full CostRAG** |

ADM (C6/C7) is active only on the long-conversation (memory) scenario; on long-document datasets C6 ≡ C4 and C7 ≡ C5 (§4.2).

C0–C7 are CostRAG's own ablation ladder. On LoCoMo they are reported **alongside** the three external memory baselines (A-MEM, MemGPT, MemoryBank — §7.3), all under one protocol and one cost-accounting scheme.

### 7.5 Pre-registered predictions

These are committed before experiments run, then verified or falsified in §5 of the paper:

| ID | Prediction | Test |
|---|---|---|
| **F1** | The two-channel index `C3` (sem+kw) does not regress vs. semantic-only `C1` on any long-document dataset (within 1pt) and improves ROUGE-1 by ≥ 1pt on NarrativeQA. | E1 |
| **F2** | On LoCoMo + Sonnet 4.6, SGT reduces planner LLM calls by ≥ 40% with F1 loss < 1pt. | E2 |
| **F3a** | On LoCoMo, ADM-proper (link-judge deferral) reduces write-side LLM tokens by ≥ 40% at no F1 change — deferral is quality-equivalent by construction (§4.5). | E3 |
| **F3b** | On LoCoMo, ADM + informativeness gating reduces write-side LLM tokens by ≥ 60% with F1 loss < 1pt. | E3 |
| **F4** | Under $ accounting, SGT's cost saving > ADM's cost saving — contradicting the token-only intuition. | E4 |
| **F5** | On GPT-4o-mini, SGT activates more aggressively than on Sonnet 4.6 (gate decisions over-ride the weaker planner more often). | E7 |
| **F6** | Each of the SGT decisive rules R2/R3/R4 agrees with the shadow-invoked planner on ≥ 80% of rounds on ≥ 2/3 datasets. | E2 |

Note that **F4 is conditional on the canonical model assignment** (planner on a balanced tier, write-side stages on budget tier); it would not hold if the planner were also assigned to a budget model. E4's price-sensitivity sweep reports the assignment region in which F4 holds.

### 7.6 Main tables and figures

**Main result table** (one per dataset, with cross-backbone rows):

```
Method               | quality | tokens/q | $/q | $/resolved | planner_calls | latency
──────────────────────────────────────────────────────────────────────────────────────
A-MEM      (baseline)        ┐
MemGPT     (baseline)        │ external memory baselines — LoCoMo only
MemoryBank (baseline)        ┘
C0 flat dense
C1 RAPTOR
C3 Hybrid-2ch
C4 +Controller
C5 +SGT
C6 +ADM
C7 +Both              ← bolded main result
```

`quality` = LLM-judge accuracy on LoCoMo (token-F1 secondary), ROUGE-L / F1 / accuracy on long-document datasets. External baseline rows appear only on LoCoMo.

**Main figure (E6)**: 3-axis Pareto plot. x = log($/query), y = F1, marker size = tokens/query. One panel per backbone. Each method a point. Frontier traced.

**Cost decomposition table (E4)**: per-stage tokens × $ for {C0, C3, C7}, showing where the 80% of $ savings live.

**Cold-start curve (E3)**: F1 vs. query index (1..N) showing ADM warm-up.

**Gate decision distribution (E2)**: pie or bar chart showing % of rounds in which R1/R2/R3/R4/R5 fired.

### 7.7 Statistical reporting

- **Confidence intervals** via bootstrap (1000 resamples) on F1 differences
- **Per-category breakdowns** for LoCoMo (already in prior paper, retained)
- **Failure analysis**: list specific queries where +Both regresses vs. baseline; classify failure mode

---

## 8. System architecture, roadmap, and build

The system architecture (module layout, key interfaces, instrumentation contract), the
implementation roadmap, the repository/build instructions, **and the current
implementation-status tracker** have been extracted to a dedicated file:

> **See [`skeleton.md`](skeleton.md).**

`skeleton.md` is the living engineering document; this file (`DESIGN.md`) is the stable
research design. The split keeps research decisions (RQs, mechanisms, predictions) separate
from implementation state, which changes far more frequently. Any change to the four stable
interfaces — `LLMClient.call`, `Index.retrieve`, `ScoreGate.decide`,
`MaterializationScheduler.on_hit/on_read_depth` — must be reflected in both files.

---

## 9. Open questions and future work

These are documented in the paper's Discussion / Future Work, not solved in this paper:

1. **Learned gate policy**: SGT rules are hand-crafted. A small classifier trained on logged trajectories could replace R5 (the ambiguous middle), potentially reducing planner calls further. Trade-off: training data dependency vs. zero-shot deployability.
2. **Budget-aware fusion knob**: the min-fusion rule could be relaxed to a temperature-parameterized softmin, exposing a single cost-quality dial. Mentioned as the most natural extension.
3. **Cooperative cache protocol**: STELA-style probe-and-fold over open-source inference engines (vLLM, SGLang) would let CostRAG re-use server-side KV cache across queries — orders-of-magnitude further savings on long-conversation workloads.
4. **Generator-side compression**: this paper does not touch the final generator call (~8K tokens dominant per query). LLMLingua-style prompt compression is orthogonal and additive.
5. **Adversarial robustness**: ADM is vulnerable to cold-probe attacks. Production deployment needs a background materialization daemon.
6. **Multi-tenant cost amortization**: across many queries from many users, materialization cost should amortize; this work measures single-user economics only.
7. **Memory evolution as a quality mechanism**: A-MEM's neighbour-revision step is scoped out of this paper (§4.4) to keep ADM a pure cost intervention. Re-introducing it as a *lazy, access-triggered* quality mechanism — evolving only the neighbours of materialized notes — is a natural composition with ADM.

---

## 10. Connection to the existing CIKM 2026 draft

The existing draft (`../latex/main.tex`) is preserved as the **starting point**. CostRAG re-frames the contribution but reuses much of the prior content:

| Existing section | CostRAG re-framing |
|---|---|
| §1 Intro | Re-written around cost-stratification thesis |
| §2 Related Work | Add EACL 2024 expansion-fails, FrugalGPT, LazyGraphRAG; academic memory baselines (A-MEM, MemGPT, MemoryBank) |
| §3 Hybrid RAPTOR | §3 becomes "2-channel weakest-link admission" (`min(sem, kw)`); the answerability channel is dropped |
| §4 Controller | Add SGT as §4.2 sub-section; ADM as §4.3 sub-section |
| §5 Experiments | Full re-execution under CostRAG protocol with $ accounting |
| §6 Limitations | Promote token-accounting protocol from Limitations to a Methodology section |
| §7 Conclusion | Lead with cost-stratification thesis + mechanism decomposition (free signals + lazy materialization) |

The narrative shift: from "two architectural contributions" (multi-channel index + agentic memory) to "two mechanisms operationalizing one principle" (free-signal gating across the read/write cost stratification).
