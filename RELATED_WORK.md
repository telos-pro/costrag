# Related Work — Curated for CostRAG

This file curates the literature surfaced during the design discussion,
organized by theme and pre-annotated with **how CostRAG positions itself
against each line of work**. Use this as the source for §2 of the
paper and for the references file.

Each entry includes:

- Cite key (suggested BibTeX identifier)
- Citation
- One-sentence summary
- One-sentence positioning vs. CostRAG

Themes:

1. Tree-organized and hierarchical RAG
2. Hybrid retrieval and document expansion (answerability channel)
3. Agentic memory systems
4. Test-time and agentic RAG controllers
5. Cost-efficient inference, routing, caching
6. Long-document / long-conversation QA benchmarks
7. Methodological inspirations (KV cache protocols, instrumentation)
8. Positioning summary table

---

## 1. Tree-organized and hierarchical RAG

This is the line CostRAG's §3 (Hybrid RAPTOR tree) directly extends.
The key axis distinguishing entries: **how the tree is constructed**
(clustering, chunking, graph) and **how it is queried** (collapsed,
traversal, bidirectional).

### `sarthi2024raptor` — the parent

> Sarthi, P., Abdullah, S., Tuli, A., Khanna, S., Goldie, A., Manning,
> C. D. (2024). *RAPTOR: Recursive Abstractive Processing for Tree-
> Organized Retrieval*. ICLR 2024. arXiv:2401.18059.

Recursive embed–cluster–summarize to build a multi-level summary tree;
retrieve via either collapsed-tree top-k or level-wise traversal.

**Positioning**: Our baseline. CostRAG keeps RAPTOR's topology, adds
the keyword channel for joint sparse+dense admission (§3), and replaces
RAPTOR's eager build with ADM lazy materialization (§4).

### `tree-rag-2025`

> *TreeRAG: Unleashing the Power of Hierarchical Storage for Enhanced
> Knowledge Retrieval in Long Documents*. ACL 2025 Findings.

Tree-Chunking for structural segmentation plus **Bidirectional
Traversal Retrieval** (root-to-leaf and leaf-to-root).

**Positioning**: Orthogonal — TreeRAG varies the traversal *direction*;
CostRAG varies the *scoring channels* and the *cost-stratified
build/access pattern*.

### `hichunk2025`

> *HiChunk: Evaluating and Enhancing Retrieval-Augmented Generation
> with Hierarchical Chunking*. arXiv:2509.11552 (2025).

Fine-tuned LLM hierarchical document chunker + **Auto-Merge**
algorithm that adaptively merges sibling chunks under a token budget.
Introduces HiCBench.

**Positioning**: HiChunk varies *granularity at query time*; CostRAG
varies *which LLM calls happen at all*. Compatible as a chunker
upstream of CostRAG.

### `hiro2024`

> Goel, K., et al. (2024). *HIRO: Hierarchical Information Retrieval
> Optimization*. arXiv:2406.09979.

Optimization layer atop hierarchical RAG that tunes traversal policy.

**Positioning**: Optimizes the *what to fetch* dimension; CostRAG
optimizes the *what to pay for* dimension.

### `frontiers-raptor-2025`

> *Enhancing RAPTOR with Semantic Chunking and Adaptive Graph
> Clustering*. Frontiers in Computer Science (2025).

Semantic chunking + Leiden-based adaptive graph clustering. Build-time
summary tokens 95,001 → 73,282; summary nodes 141 → 34 (76% reduction);
**QuALITY 65.5%** peak accuracy.

**Positioning**: A direct competitor on build-time cost. Their lever
is *clustering substrate*; ours is *deferred materialization*. The two
compose.

### `dtcrs2025`

> *Dynamic Tree Construction for Recursive Summarization* (DTCRS).
> ACL 2025 long papers.

Dynamic tree construction that adapts depth and breadth.

**Positioning**: Varies *tree shape*; CostRAG varies *node lifecycle*.

### `adrap2024`

> *Recursive Abstractive Processing for Retrieval in Dynamic Datasets*
> (adRAP). arXiv:2410.01736 (2024).

Incremental update of RAPTOR's tree as documents are added/removed.

**Positioning**: Closest to ADM in spirit (lazy/adaptive build), but
operates on **document churn**, not on **query access patterns**.
CostRAG's trigger is retrieval hits; adRAP's is corpus deltas.

### `lazygraphrag2024`

> Microsoft Research. *LazyGraphRAG: Setting a New Standard for Quality
> and Cost*. Microsoft Research Blog (2024).

Defers expensive LLM processing to query time; **indexing cost 0.1%
of GraphRAG** (1000× reduction); single budget parameter for cost-
quality trade-off.

**Positioning**: The closest philosophical sibling to CostRAG. Both
defer LLM calls. Differences: (a) LazyGraphRAG operates on graph RAG;
CostRAG on tree RAG + memory. (b) LazyGraphRAG's single knob is a
*relevance test budget* at query time; CostRAG's mechanisms are
(SGT) score-derived termination AND (ADM) per-node lifecycle.

### `graphrag2024`

> Edge, D., et al. (2024). *From Local to Global: A Graph RAG Approach
> to Query-Focused Summarization*. arXiv:2404.16130.

Entity/community graph over corpus for query-focused summarization.

**Positioning**: Background reference; CostRAG operates on trees +
memory, not entity graphs.

### `graphreader2024`

> Li, S., et al. (2024). *GraphReader: Building Graph-based Agent to
> Enhance Long-Context Abilities of Large Language Models*.

Agent traverses a graph of document units.

**Positioning**: Test-time graph traversal; CostRAG's controller is
test-time but operates on tree/memory and gates via score signals.

---

## 2. Hybrid retrieval and document expansion (the answerability question)

This section is **critical for RQ1** (whether the answerability channel
survives). The most important entry is `weller2024fail` — its central
finding *predicts* the answerability channel will not help CostRAG's
strong retrievers.

### `karpukhin2020dpr`

> Karpukhin, V., et al. (2020). *Dense Passage Retrieval for Open-
> Domain Question Answering*. EMNLP 2020.

Foundation of dense retrieval.

### `khattab2020colbert`

> Khattab, O., Zaharia, M. (2020). *ColBERT: Efficient and Effective
> Passage Search via Contextualized Late Interaction over BERT*. SIGIR 2020.

Late-interaction hybrid; influence on hybrid scoring.

### `nogueira2019doc2query`

> Nogueira, R., Lin, J. (2019). *Document Expansion by Query
> Prediction*. arXiv:1904.08375.

Generate hypothetical questions, append to documents, then index.

**Positioning**: The conceptual ancestor of our answerability channel.
We add (a) per-tree-node generation (not just leaves) and (b)
weakest-link admission rather than expansion-of-index.

### `nogueira2020doctttttquery`

> Nogueira, R., Lin, J. (2020). *From doc2query to docTTTTTquery*.

T5-based document expansion; significant gains over doc2query.

### `gospodinov2023doc2query-minus`

> Gospodinov, M., MacAvaney, S., Macdonald, C. (2023). *Doc2Query--:
> When Less is More*. ECIR 2023.

**Filtering** poor doc2query outputs improves retrieval +16%, cuts
latency -23%, cuts index size -33%.

**Positioning**: Evidence that **unfiltered expansion actively hurts**.
CostRAG's existing answerability channel has no quality filter — a
warning for RQ1. Mentioned in our analysis as evidence the channel
may not be worth keeping.

### `doc2querypp2025`

> *Doc2Query++: Topic-Coverage Based Document Expansion*.
> arXiv:2510.09557 (2025).

Topic-guided expansion that robustly improves both sparse and dense.

**Positioning**: Recent counter-evidence — expansion *can* help when
topic-guided. Read as: if E1 keeps answerability, topic-guidance is a
direction.

### `weller2024fail` — **most important for RQ1**

> Weller, O., Lo, K., et al. (2024). *When do Generative Query and
> Document Expansions Fail? A Comprehensive Study Across Methods,
> Retrievers, and Datasets*. EACL 2024 Findings.

Across **11 expansion methods × 12 datasets × 24 retrievers**: strong
negative correlation between retriever strength and expansion gain.
**Expansions help weak retrievers, hurt strong ones**. Recipe:
"otherwise, avoid expansions to keep the relevance signal clear."

**Positioning**: This finding **predicts** CostRAG's answerability
channel should be neutral-to-harmful on modern OpenAI embeddings.
Direct evidence motivating the E1 ablation. Cited as the single most
important piece of related work for RQ1.

### `llm-qe-fails2025`

> *LLM-based Query Expansion Fails for Unfamiliar and Ambiguous
> Queries*. arXiv:2505.12694 (2025).

Adds the failure mode: LLM expansions introduce hallucinated entities
when the LLM lacks knowledge of the query.

**Positioning**: Second-order evidence that answerability/HyDE-style
expansions are not free.

### `gao2022hyde`

> Gao, L., et al. (2022). *Precise Zero-Shot Dense Retrieval without
> Relevance Labels*. arXiv:2212.10496.

HyDE: query → hypothetical document → embed → retrieve.

**Positioning**: HyDE expands **query-side**; our answerability channel
expands **document-side** (questions a passage can answer). We frame
the answerability channel as **inverse HyDE**.

### `multihyde2025`

> *Enhancing Financial RAG with Agentic AI and Multi-HyDE*.
> arXiv:2509.16369 (2025).

Multi-perspective hypothetical documents; +11.2% accuracy on financial
QA. But: also identifies that LLM-generated hypothetical docs introduce
**hallucinated figures** in numerical domains.

**Positioning**: Same lesson as `weller2024fail`: expansion needs
filtering to be safe.

### `qa-expand2025`

> *QA-Expand: Multi-Question Answer Generation for Enhanced Query
> Expansion*. arXiv:2502.08557 (2025).

Generates question-answer pairs; evaluation module filters redundant
pseudo-answers.

### `tcde2025`

> *TCDE: Topic-Centric Dual Expansion of Queries and Documents*.
> arXiv:2512.17164 (2025).

Joint query + doc expansion guided by topic clusters.

---

## 3. Agentic memory systems

The line CostRAG's §4.1 (long-term layer) extends.

### `park2023genagents`

> Park, J. S., et al. (2023). *Generative Agents: Interactive Simulacra
> of Human Behavior*. UIST 2023.

External memory as substrate for long-horizon agent behavior.

### `zhong2024memorybank`

> Zhong, W., et al. (2024). *MemoryBank: Enhancing Large Language Models
> with Long-Term Memory*. AAAI 2024.

Time-aware long-term memory with Ebbinghaus-curve consolidation.

### `packer2023memgpt`

> Packer, C., et al. (2023). *MemGPT: Towards LLMs as Operating Systems*.
> arXiv:2310.08560.

Tiered memory (main / recall / archival) with explicit paging.

**Positioning**: Different abstraction — MemGPT manages context window
as memory; CostRAG manages an external retrievable index of memories.
Letta is the 2026 evolution of MemGPT as a product.

### `xu2025amem`

> Xu, W., et al. (2025). *A-MEM: Agentic Memory for LLM Agents*.
> arXiv:2502.12110.

Zettelkasten-style structured notes with LLM-generated metadata, links,
and incremental index maintenance.

**Positioning**: Our direct long-term layer baseline. CostRAG's ADM
makes A-MEM's link evolution **lazy** — the dominant write-side cost.

### `kang2025memoryos`

> Kang, J., et al. (2025). *Memory OS of AI Agent*. arXiv:2506.06326.

Layered short/medium/long-term memory with promotion policies.

### `zhou2025mem1`

> Zhou, S., Qu, X., Wu, X., Kim, S., et al. (2025). *MEM1: Learning
> to Synergize Memory and Reasoning for Efficient Long-Horizon Agents*.
> arXiv:2506.15841.

Jointly compresses memory and reasoning at test time.

### `wu2025membench`

> Tan, X., Zhang, B., Ma, J., et al. (2025). *MemBench*. ACL 2025
> Findings, pp. 19336–19352.

Multi-dimensional memory evaluation benchmark.

### Commercial memory products — *deliberately excluded*

Mem0, MemMachine, Zep and Letta are commercial memory products whose
headline numbers (e.g. Mem0 "LoCoMo 92.5", MemMachine "80% fewer
tokens", Zep "75.14%") appear only on company blogs, under inconsistent
and non-peer-reviewed protocols. **CostRAG does not cite or tabulate
these numbers.** A sound absolute-$ comparison requires re-running every
system under one protocol; we therefore restrict the comparison group to
the three academic memory systems re-run by us (`xu2025amem`,
`packer2023memgpt`, `zhong2024memorybank` — see §3 entries and §7.3 of
`DESIGN.md`). Commercial products may be mentioned in the paper's
discussion as evidence that industry is converging on write-side token
reduction, but never as measured comparators.

### `agentmem-2026`

> *Agentic Memory: Learning Unified Long-Term and Short-Term Memory
> Management for Large Language Model Agents*. arXiv:2601.01885.

Unified short/long memory under a single agent policy.

---

## 4. Test-time and agentic RAG controllers

The line CostRAG's §4.2 (test-time controller / SGT) extends.

### `yao2024tot`

> Yao, S., et al. (2023). *Tree of Thoughts*. NeurIPS 2023.

Test-time tree search over reasoning paths.

### `madaan2023selfrefine`

> Madaan, A., et al. (2023). *Self-Refine: Iterative Refinement with
> Self-Feedback*. NeurIPS 2023.

LLM iteratively refines its own output.

### `wang2023plansolve`

> Wang, L., et al. (2023). *Plan-and-Solve Prompting*. ACL 2023.

Plan first, then execute.

### `xu2024sic`

> Xu, S., et al. (2024). *Search-in-the-Chain*. WWW 2024.

Interleaved chain-of-thought + retrieval.

### `yu2023chainofnote`

> Yu, W., et al. (2023). *Chain-of-Note: Enhancing Robustness in RAG
> Models*. arXiv:2311.09210.

Reading-note style intermediate reasoning.

### `planrag2024`

> Microsoft Research. *Plan*RAG: Efficient Test-Time Planning for
> Retrieval Augmented Generation*. arXiv:2410.20753.

Test-time DAG planning isolates reasoning plan from working memory.

**Positioning**: Plan*RAG produces a plan **before** retrieval;
CostRAG's SGT is **reactive** — decides each round on the fly. Both
gate the planner LLM but in different regimes.

### `search-r1-2025`

> Jin, P. G., et al. (2025). *Search-R1: Training LLMs to Reason and
> Leverage Search Engines with Reinforcement Learning*.
> arXiv:2503.09516.

RL-trained policy for multi-turn search.

**Positioning**: Search-R1 *trains* a policy; CostRAG's SGT is
*zero-shot rules*. We sit at the lighter end of the spectrum and
explicitly position against trained policies.

### `r3-rag-2025`

> *R3-RAG: Learning Step-by-Step Reasoning and Retrieval for LLMs via
> Reinforcement Learning*. EMNLP 2025 Findings.

Step-wise RL for reason+retrieve.

### `r1-searcher-pp-2025`

> *R1-Searcher++: Incentivizing Dynamic Knowledge Acquisition*.
> arXiv:2505.17005.

Internal + external knowledge with dynamic routing.

### `adaptive-rag-2025`

> *Adaptive-RAG: Dynamic Retrieval Systems*. (multiple 2025 sources)

Query-complexity classifier routes among retrieval strategies.

**Positioning**: Adaptive-RAG routes *across pipelines*; CostRAG's SGT
gates *within* a single pipeline. Composable.

### `ragrouter-bench-2026`

> *Lightweight Query Routing for Adaptive RAG: A Baseline Study on
> RAGRouter-Bench*. arXiv:2604.03455.

Benchmark for adaptive RAG routers; lightweight TF-IDF + SVM achieves
93.2% routing accuracy, 28.1% token savings.

### `graphrag-router-2026`

> *GraphRAG-Router*. arXiv:2604.16401.

Cost-efficient RL routing over graph RAG.

### `corrective-rag-2024`

> *Corrective Retrieval Augmented Generation* (CRAG). OpenReview.

Lightweight retrieval evaluator + corrective actions (search expand,
filter, refine).

### `self-rag-2024`

> Asai, A., et al. *Self-RAG*. ICLR 2024.

Self-reflection on retrieval quality and answer faithfulness.

**Positioning**: Self-RAG and CRAG operate on **retrieval quality**;
SGT operates on **whether to call the planner LLM at all**. Compatible.

### `sok-agentic-rag-2026`

> *SoK: Agentic Retrieval-Augmented Generation: Taxonomy, Architectures,
> Evaluation, and Research Directions*. arXiv:2603.07379 (March 2026).

Formalizes agentic RAG as **finite-horizon POMDP**; structural mapping
of control-flow primitives.

**Positioning**: We cite this for the POMDP formalization and use it
to position SGT as a **deterministic prefilter on the policy**, rather
than a learned policy itself.

### `agentic-rag-survey-2026`

> *Agentic Retrieval-Augmented Generation: A Survey on Agentic RAG*.
> arXiv:2501.09136.

Taxonomy: single-agent, multi-agent, hierarchical, corrective,
adaptive, graph-based.

### `bats-2025`

> *Budget-Aware Tool-Use Enables Effective Agent Scaling*.
> arXiv:2511.17006.

BATS: dynamic budget-aware planning/verification.

### `test-time-corpus-feedback-2025`

> *Test-time Corpus Feedback: From Retrieval to RAG*. arXiv:2508.15437.

Online feedback from corpus to retriever at test time.

---

## 5. Cost-efficient inference, routing, caching

This section grounds the **methodological re-framing** to absolute
$-cost. Each entry is either prior art on cost (which CostRAG cites
to justify the framing) or a complementary mechanism (which CostRAG
positions as orthogonal/composable).

### `chen2023frugalgpt`

> Chen, L., Zaharia, M., Zou, J. (2023). *FrugalGPT: How to Use Large
> Language Models While Reducing Cost and Improving Performance*.

Model cascading (cheap → expensive); 85% cost reduction at 95%
quality retention.

**Positioning**: CostRAG's stage-stratified model assignment **borrows
this idea** — different stages run on different tiers. We extend by
making the stages observable (per-stage cost attribution) and by
gating expensive stages with mechanism-level signals (SGT/ADM).

### `llmlingua2023`

> Jiang, H., Wu, Q., et al. (2023). *LLMLingua: Compressing Prompts for
> Accelerated Inference of Large Language Models*. Microsoft Research.

Prompt compression: 2–5× reduction with minimal quality loss.

### `llmlingua2-2024`

> Pan, Z., et al. (2024). *LLMLingua-2: Data Distillation for Efficient
> and Faithful Task-Agnostic Prompt Compression*.

20× compression with 1.5pt drop; 1.6×–2.9× end-to-end speedup.

**Positioning**: Generator-side compression; orthogonal to SGT/ADM.
Cited as Future Work item #4 in DESIGN.md.

### `xrag-2024`

> Cheng, X., et al. (2024). *xRAG: Extreme Context Compression for
> Retrieval-augmented Generation with One Token*. NeurIPS 2024.

Extreme compression: 175 tokens → 1 token.

### `agentic-plan-cache-2025`

> *Agentic Plan Caching: Test-Time Memory for Fast and Cost-Efficient
> LLM Agents*. arXiv:2506.14852.

50.31% cost reduction, 27.28% latency reduction via plan caching.

**Positioning**: Closest cousin of SGT — both cache decision logic.
SGT gates *via score signal*; agentic plan cache *reuses prior
plans*. Composable.

### `dynamic-early-exit-2025`

> *Dynamic Early Exit in Reasoning Models*. arXiv:2504.15895.

Reasoning models exit when "enough is enough"; 66% output reduction.

### `selfbudgeter-2025`

> *SelfBudgeter: Adaptive Token Allocation for Efficient LLM Reasoning*.
> arXiv:2505.11274.

Adaptive per-task reasoning budget.

### `eet-2026`

> *EET: Experience-Driven Early Termination for Cost-Efficient
> Software Engineering Agents*. arXiv:2601.05777.

Early termination via learned experience signals.

### `hermes-2025`

> MIT CSAIL. *HERMES: Understanding and Optimizing Multi-Stage AI
> Inference Pipelines*. 2025.

Models RAG stages across hardware hierarchies.

**Positioning**: Systems-side cost framework; CostRAG operates at the
mechanism level above this. Compatible.

### `heterrag-2025`

> *HeterRAG: Heterogeneous Processing-in-Memory Acceleration for RAG*.

Hardware (PIM) acceleration for RAG.

### `prompt-cache-2024`

> Anthropic. *Prompt Caching* (2024 launch).

Up to 90% input-token cost reduction and 85% latency reduction on
long stable prefixes.

**Positioning**: Server-side cache; CostRAG's reductions are client-
side, mechanism-level. They compose — STELA (below) shows how.

### `llm-routing-2025`

> Multiple 2025 sources (TianPan, IBM Research, MindStudio): *LLM
> Routing and Model Cascades*.

Cascading routers cut RAG costs 27–55%; 60–300× price spread across
tiers.

**Positioning**: Justifies the per-stage model assignment central to
CostRAG's $-cost framing.

---

## 6. Long-document / long-conversation QA benchmarks

### `kovcisky2018narrativeqa`

> Kočiský, T., et al. (2018). *The NarrativeQA Reading Comprehension
> Challenge*. TACL.

Long narrative QA; dispersed evidence.

### `dasigi2021qasper`

> Dasigi, P., et al. (2021). *A Dataset of Information-Seeking Questions
> and Answers Anchored in Research Papers* (QASPER). NAACL 2021.

Scientific paper QA; terminology-dense.

### `pang2022quality`

> Pang, R. Y., et al. (2022). *QuALITY: Question Answering with Long
> Input Texts, Yes!*. NAACL 2022.

Long-document multiple choice.

**Positioning**: The boundary-case dataset — single-channel RAPTOR
outperforms the existing tri-channel Hybrid RAPTOR. CostRAG predicts
this in §3.2 as the disjunctive-vs-conjunctive failure mode and uses
it as a deliberate "honest negative" experiment.

### `maharana2024locomo`

> Maharana, A., et al. (2024). *Evaluating Very Long-Term Conversational
> Memory of LLM Agents* (LoCoMo). ACL 2024.

300 turns × 9K tokens average per dialogue; 5 QA categories. Newer
versions extend to 32 sessions / 600 turns / 16K tokens with
multimodality.

**Positioning**: Our long-conversation benchmark. We use the full
`locomo10` QA set with per-category reporting. All compared systems —
CostRAG C0–C7 and the three academic baselines (A-MEM, MemGPT,
MemoryBank) — are re-run by us under one protocol with one cost
accounting; we do not import scores from other papers or product blogs.
LoCoMo's primary metric is LLM-judge accuracy with token-F1 secondary
(see `EVAL.md`).

### `evaluating-long-term-memory-2025`

> *Evaluating Long-Term Memory for Long-Context QA*. arXiv:2510.23730.

Methodology study on long-term memory eval.

### `benchmark-long-term-memory-2025`

> *Benchmarking and Enhancing Long-Term Memory in LLMs*. arXiv:2510.27246.

Multi-protocol long-term memory evaluation.

---

## 7. Methodological inspirations (KV cache, instrumentation)

These are non-RAG references that shape CostRAG's **methodology**:
absolute-token reporting, stage-stratified cost accounting, JSONL
instrumentation, "second-use" mechanism design. Some are products
rather than papers but worth referencing in the discussion.

### `stela-2026` (internal reference)

> STELA: Stable prefix · Tiered bands · Ephemeral tail · Layered
> adapters · Anchored marks. Janus-Prompt v2 reference implementation.

Five-primitive prompt protocol (`place / pin / mark / fold / refresh`)
+ one ordering invariant. Strict commitment: **report absolute
cache_read and raw_input, not ratios** ("ratios can be cheated by
shrinking the denominator").

**Positioning**: CostRAG's methodology — absolute-only reporting,
stage tagging via thread-local context, JSONL usage log — adopts
STELA's discipline wholesale. Cited as the immediate inspiration for
the cost-stratified framing.

### `rtk-2026` (internal reference)

> RTK (Rust Token Killer): high-performance CLI proxy reducing LLM
> token consumption by 60–90%.

Four compression strategies (filter / group / truncate / dedupe) per
command type; `rtk gain` analytics; tee-on-failure (cheap default,
full on demand).

**Positioning**: Inspiration for (a) CostRAG's per-stage compression
taxonomy, (b) the `costrag analyze` CLI design, (c) the
"retrieval-triggered materialization" pattern (analogous to tee-on-
failure).

### `anthropic-prompt-cache-2024`

> Anthropic. (2024). *Prompt Caching* technical note.

KV cache reuse on stable prefixes.

### `lmcache-2025`

> *LMCache: An Efficient KV Cache Layer for Enterprise-Scale LLM
> Inference*. Technical report (2025).

Cross-request KV cache layer.

### `vllm-sglang-cache`

> vLLM and SGLang open-source inference engines' KV cache primitives:
> pin / radix_lock / fork_from_path / replace_suffix.

**Positioning**: The infrastructure CostRAG could exploit in a
follow-up paper (Future Work item #3: cooperative cache protocol over
open-source inference servers).

---

## 8. Positioning summary table

How each line relates to CostRAG's two mechanisms:

| Line of work | Acts on | Free signal used? | Reports absolute $? | CostRAG composition |
|---|---|---|---|---|
| RAPTOR / Hybrid RAPTOR | Build-time tree | — | No | Base for §3 |
| TreeRAG / HiChunk / DTCRS | Tree shape, granularity | — | No | Orthogonal |
| LazyGraphRAG | Query-time index | Yes (relevance budget) | Indexing only | Cousin: defers LLM |
| Doc2Query family | Document expansion | — | No | Direct ancestor of answerability channel |
| Weller 2024 | Expansion evaluation | — | No | **Motivates RQ1** |
| MemGPT / A-MEM / MemoryBank | Memory layer | No | No | **Re-run baselines** (one protocol) |
| Mem0 / MemMachine / Zep / Letta | Memory layer (commercial) | No | Blog ratios | **Excluded** — not peer-reviewed, inconsistent protocols |
| Plan*RAG / Search-R1 / R3-RAG | Test-time policy | No (Plan*RAG); RL-trained (R1/R3) | No | Composable; we're zero-shot |
| Self-RAG / CRAG | Retrieval evaluator | Yes (retrieval quality) | No | Compatible |
| Adaptive-RAG / RAGRouter | Pipeline routing | Yes (complexity) | Token ratios | Composable |
| SoK 2026 | POMDP framing | — | — | Theory frame for SGT |
| FrugalGPT / LLM routers | Model selection | — | Yes (some) | Adopted in §4.2 |
| LLMLingua / xRAG | Generator-side | — | Token ratios | Future Work |
| Plan caching | Decision reuse | Yes (plan similarity) | Some | Closest SGT cousin |
| STELA | Prompt protocol | Yes (order invariant) | **Yes (absolute)** | **Methodology source** |

The pattern: **few works combine "free signal gating" with "absolute
$-cost reporting"**, and **none** apply that combination to long-form
QA over heterogeneous (write-side + read-side) cost stages. That gap
is where CostRAG positions its contribution.

---

## 9. Suggested §2 outline for the paper

Translating the above into paper structure, §2 should have **five
subsections**, each ≤ 1 paragraph:

**§2.1 Tree-organized and hierarchical RAG.** Position relative to
RAPTOR, TreeRAG, HiChunk, DTCRS, LazyGraphRAG. Anchor: "These works
vary the *tree shape* or *traversal* dimension; we vary the *cost-
stratified lifecycle* dimension orthogonally."

**§2.2 Document expansion and the answerability question.** Cite
Doc2Query / DocT5Query / HyDE / Doc2Query++ / Weller 2024. Anchor:
"The literature predicts expansion harms strong retrievers (Weller
2024); we test this prediction in E1 and condition our design on
the outcome."

**§2.3 Agentic memory systems.** Cite MemGPT, A-MEM, MemoryBank,
MemoryOS, MEM1 (the three baselines plus academic peers). Anchor: "Existing memory systems report
relative cost reductions; we report absolute $-per-resolved under
stage-stratified pricing, exposing the asymmetric value of read-side
vs. write-side mechanisms."

**§2.4 Test-time RAG controllers.** Cite Plan*RAG, Search-R1,
Self-RAG, CRAG, Adaptive-RAG, SoK 2026. Anchor: "Existing controllers
are either trained policies (Search-R1, R3-RAG) or static plans
(Plan*RAG); SGT is a deterministic prefilter that uses free retrieval
signals to gate the planner LLM."

**§2.5 Cost-efficient inference.** Cite FrugalGPT, LLMLingua,
Anthropic prompt cache, plan caching, LLM routing. Anchor: "These
mechanisms operate orthogonally — at the model-selection, generator-
prompt, or server-cache layer; CostRAG operates at the **stage-gating**
layer and reports cost as absolute dollars rather than token ratios."

A 6th paragraph may distinguish CostRAG's methodology contribution
(absolute-only $-cost; stage-tagged JSONL instrumentation; pre-
registered predictions) — connect to STELA as the methodological
inspiration.
