# References — Ranked by Relevance to CostRAG

All papers cited across the design discussion, ranked into 4 relevance
tiers. Each entry includes a one-line relevance note and the canonical
URL.

> **Companion to [RELATED_WORK.md](RELATED_WORK.md)**: that file groups
> by theme (for §2 paper structure); this one ranks by importance to
> CostRAG (for citation priority + bib management).

---

## ⭐⭐⭐ Tier 1 — Direct foundations / immediate competitors / decision drivers

Cite in §1 / §2 / §5. Without these the paper's central claims do not
make sense.

| # | Cite key | Why it's tier-1 | URL |
|---|---|---|---|
| 1 | **`sarthi2024raptor`** | Direct parent of §3. CostRAG's tree extends RAPTOR's recursive embed-cluster-summarize topology. | https://arxiv.org/abs/2401.18059 |
| 2 | **`xu2025amem`** | Direct parent of §4.1. CostRAG's long-term memory layer extends A-MEM; ADM lazy-link evolution is the key change. | https://arxiv.org/abs/2502.12110 |
| 3 | **`weller2024fail`** | Critical RQ1 evidence. Predicts the answerability channel should not help strong retrievers — motivates the E1 ablation that gates the whole paper's direction. | https://aclanthology.org/2024.findings-eacl.134/ ; arxiv: https://arxiv.org/abs/2309.08541 |
| 4 | **`lazygraphrag2024`** | Closest philosophical sibling. Both defer LLM to query-time; we differ in mechanism (SGT free-signal + ADM per-node lifecycle) and in domain (tree+memory, not graph). | https://www.microsoft.com/en-us/research/blog/lazygraphrag-setting-a-new-standard-for-quality-and-cost/ |
| 5 | **`maharana2024locomo`** | Main long-conversation benchmark. CostRAG uses `locomo10` + 150-sample balanced protocol. | https://arxiv.org/abs/2402.17753 ; project: https://snap-research.github.io/locomo/ |
| 6 | **`mem0-2026`** | Direct cost comparator. Their 92.5 / ~7k tokens/call is the public bar to beat or position against. Demonstrates the "absolute vs. ratio" methodological gap CostRAG fills. | https://mem0.ai/blog/mem0-the-token-efficient-memory-algorithm ; bench: https://mem0.ai/research |
| 7 | **`memmachine-2025`** | Direct cost comparator. 80% fewer tokens than Mem0 via hierarchical summarization rather than per-message extraction. | blog: https://memmachine.ai/blog/2025/12/memmachine-v0.2-delivers-top-scores-and-efficiency-on-locomo-benchmark/ ; arxiv: https://arxiv.org/abs/2604.04853 |
| 8 | **`gao2022hyde`** | The conceptual ancestor of the answerability channel. CostRAG frames the answerability channel as **inverse HyDE**. | https://arxiv.org/abs/2212.10496 |

---

## ⭐⭐ Tier 2 — Strongly relevant (definitely cited in §2)

These shape one specific section or sub-mechanism, but are not central
to every paragraph of the paper.

### 2.A Document expansion (informs the answerability channel discussion)

| # | Cite key | Relevance | URL |
|---|---|---|---|
| 9 | **`nogueira2019doc2query`** | The original document-expansion paper. Conceptual root of answerability. | https://arxiv.org/abs/1904.08375 |
| 10 | **`nogueira2020doctttttquery`** | T5-based successor — the practical baseline for document-side expansion. | https://github.com/castorini/docTTTTTquery |
| 11 | **`gospodinov2023doc2query-minus`** | Filtering bad expansions yields +16% retrieval, -23% latency, -33% index. Direct evidence that unfiltered expansion (like the current Hybrid RAPTOR) hurts. | https://arxiv.org/abs/2301.03266 |
| 12 | **`doc2querypp2025`** | Recent counter-evidence: topic-coverage-guided expansion does help. Read as: if E1 keeps the channel, topic-guidance is a follow-up direction. | https://arxiv.org/abs/2510.09557 |
| 13 | **`llm-qe-fails2025`** | Second-order evidence: LLM expansions hallucinate when LLM lacks query knowledge. | https://arxiv.org/abs/2505.12694 |

### 2.B Tree / hierarchical variants (informs §3 positioning)

| # | Cite key | Relevance | URL |
|---|---|---|---|
| 14 | **`tree-rag-2025`** | Bidirectional traversal variant. Orthogonal axis (traversal direction). | https://aclanthology.org/2025.findings-acl.20/ |
| 15 | **`hichunk2025`** | Hierarchical chunking + auto-merge under token budget. Most direct "cost-aware tree retrieval" competitor (token-only, not $). | https://arxiv.org/abs/2509.11552 |
| 16 | **`frontiers-raptor-2025`** | Enhanced RAPTOR with semantic chunking + adaptive graph clustering. 76% summary-node reduction; reaches QuALITY 65.5%. Closest *build-time cost* competitor. | https://www.frontiersin.org/journals/computer-science/articles/10.3389/fcomp.2025.1710121/full |
| 17 | **`adrap2024`** | Adaptive recursive abstractive processing for dynamic corpora. Closest "lazy build" sibling on the document-churn axis. | https://arxiv.org/abs/2410.01736 |
| 18 | **`dtcrs2025`** | Dynamic tree construction; ACL 2025 long. | https://aclanthology.org/2025.acl-long.536.pdf |

### 2.C Test-time controllers (informs §4.2 / SGT positioning)

| # | Cite key | Relevance | URL |
|---|---|---|---|
| 19 | **`planrag2024`** | Closest "test-time planning" alternative; produces a static DAG plan. CostRAG SGT is reactive instead. | https://arxiv.org/abs/2410.20753 |
| 20 | **`search-r1-2025`** | RL-trained search policy. We're zero-shot rule-based; we explicitly position against this. | https://arxiv.org/abs/2503.09516 |
| 21 | **`sok-agentic-rag-2026`** | POMDP formalization of agentic RAG. Provides the theoretical frame for positioning SGT as a deterministic prefilter on the policy. | https://arxiv.org/abs/2603.07379 |
| 22 | **`corrective-rag-2024`** | CRAG: retrieval evaluator + corrective actions. Conceptually closest to SGT but acts on retrieval quality rather than planner-call gating. | https://openreview.net/forum?id=JnWJbrnaUE |
| 23 | **`self-rag-2024`** | Self-reflection on retrieval + faithfulness. Compatible with CostRAG. | https://arxiv.org/abs/2310.11511 |
| 24 | **`adaptive-rag-2024`** | Query-complexity routing across retrieval pipelines. Composable with CostRAG. | https://arxiv.org/abs/2403.14403 |
| 25 | **`r3-rag-2025`** | Step-by-step RL for reason+retrieve. | https://arxiv.org/abs/2505.23794 |
| 26 | **`r1-searcher-pp-2025`** | Internal+external knowledge under dynamic routing. | https://arxiv.org/abs/2505.17005 |

### 2.D Memory systems (informs §4.1 / Mem0 / MemMachine context)

| # | Cite key | Relevance | URL |
|---|---|---|---|
| 27 | **`packer2023memgpt`** | Tiered memory; OS-style abstraction. The history line before A-MEM/Mem0/Letta. | https://arxiv.org/abs/2310.08560 |
| 28 | **`zhou2025mem1`** | Joint memory + reasoning compression at test time. | https://arxiv.org/abs/2506.15841 |
| 29 | **`kang2025memoryos`** | Layered short/medium/long memory with promotion. | https://arxiv.org/abs/2506.06326 |
| 30 | **`wu2025membench`** | Multi-dimensional memory evaluation benchmark. | ACL 2025 Findings, pp. 19336–19352 (search ACL Anthology) |

### 2.E Cost-efficiency (informs the methodology re-framing)

| # | Cite key | Relevance | URL |
|---|---|---|---|
| 31 | **`chen2023frugalgpt`** | The model-cascading classic that justifies stage-stratified model assignment. | https://arxiv.org/abs/2305.05176 |
| 32 | **`agentic-plan-cache-2025`** | Plan caching: 50% cost reduction. Closest cousin to SGT — both cache decision logic. | https://arxiv.org/abs/2506.14852 |
| 33 | **`llmlingua2-2024`** | Prompt compression for generator-side savings. Composable with CostRAG (Future Work). | https://llmlingua.com/llmlingua2.html |
| 34 | **`xrag-2024`** | Extreme context compression (175 → 1 token). | https://arxiv.org/abs/2405.13792 |
| 35 | **`bats-2025`** | Budget-Aware Test-time Scaling. | https://arxiv.org/abs/2511.17006 |

### 2.F Benchmarks (cited in §5)

| # | Cite key | Relevance | URL |
|---|---|---|---|
| 36 | **`kovcisky2018narrativeqa`** | Long-doc QA benchmark. | https://arxiv.org/abs/1712.07040 |
| 37 | **`dasigi2021qasper`** | Scientific paper QA. | https://arxiv.org/abs/2105.03011 |
| 38 | **`pang2022quality`** | Long-doc multiple choice — the "honest boundary" dataset where current Hybrid RAPTOR regresses. | https://arxiv.org/abs/2112.08608 |

---

## ⭐ Tier 3 — Background / contextual

Useful background; cite if space permits or for completeness.

### 3.A Foundations of dense / hybrid retrieval

| # | Cite key | URL |
|---|---|---|
| 39 | `karpukhin2020dpr` (Dense Passage Retrieval, EMNLP 2020) | https://arxiv.org/abs/2004.04906 |
| 40 | `khattab2020colbert` (ColBERT, SIGIR 2020) | https://arxiv.org/abs/2004.12832 |
| 41 | `lewis2020rag` (original RAG, NeurIPS 2020) | https://arxiv.org/abs/2005.11401 |
| 42 | `gao2023ragsurvey` (RAG Survey, 2023) | https://arxiv.org/abs/2312.10997 |

### 3.B Other expansion / query rewriting

| # | Cite key | URL |
|---|---|---|
| 43 | `multihyde2025` (Multi-HyDE for financial RAG) | https://arxiv.org/abs/2509.16369 |
| 44 | `qa-expand2025` | https://arxiv.org/abs/2502.08557 |
| 45 | `tcde2025` (Topic-Centric Dual Expansion) | https://arxiv.org/abs/2512.17164 |

### 3.C Other agentic memory / agents

| # | Cite key | URL |
|---|---|---|
| 46 | `park2023genagents` (Generative Agents, UIST 2023) | https://arxiv.org/abs/2304.03442 |
| 47 | `zhong2024memorybank` (MemoryBank, AAAI 2024) | https://arxiv.org/abs/2305.10250 |
| 48 | `agentmem-2026` (unified short/long memory policy) | https://arxiv.org/abs/2601.01885 |

### 3.D Test-time reasoning (background)

| # | Cite key | URL |
|---|---|---|
| 49 | `yao2024tot` (Tree of Thoughts, NeurIPS 2023) | https://arxiv.org/abs/2305.10601 |
| 50 | `madaan2023selfrefine` (Self-Refine, NeurIPS 2023) | https://arxiv.org/abs/2303.17651 |
| 51 | `wang2023plansolve` (Plan-and-Solve, ACL 2023) | https://arxiv.org/abs/2305.04091 |
| 52 | `xu2024sic` (Search-in-the-Chain, WWW 2024) | https://arxiv.org/abs/2304.14732 |
| 53 | `yu2023chainofnote` (Chain-of-Note) | https://arxiv.org/abs/2311.09210 |

### 3.E Other graph / hierarchical RAG

| # | Cite key | URL |
|---|---|---|
| 54 | `edge2024graphrag` (GraphRAG) | https://arxiv.org/abs/2404.16130 |
| 55 | `li2024graphreader` (GraphReader) | https://arxiv.org/abs/2406.14550 |
| 56 | `hiro2024` (HIRO Hierarchical Information Retrieval Opt.) | https://arxiv.org/abs/2406.09979 |

### 3.F Other cost / efficiency

| # | Cite key | URL |
|---|---|---|
| 57 | `llmlingua2023` (LLMLingua v1) | https://llmlingua.com/llmlingua.html |
| 58 | `dynamic-early-exit-2025` | https://arxiv.org/abs/2504.15895 |
| 59 | `selfbudgeter-2025` | https://arxiv.org/abs/2505.11274 |
| 60 | `eet-2026` (Experience-Driven Early Termination) | https://arxiv.org/abs/2601.05777 |
| 61 | `hermes-2025` (MIT, multi-stage inference) | https://people.csail.mit.edu/suvinay/pubs/2025.hermes.arxiv.pdf |
| 62 | `heterrag-2025` (PIM acceleration) | https://dl.acm.org/doi/10.1145/3695053.3731089 |
| 63 | `test-time-corpus-feedback-2025` | https://arxiv.org/abs/2508.15437 |

### 3.G Adaptive routing / Surveys

| # | Cite key | URL |
|---|---|---|
| 64 | `ragrouter-bench-2026` | https://arxiv.org/abs/2604.03455 |
| 65 | `graphrag-router-2026` | https://arxiv.org/abs/2604.16401 |
| 66 | `agentic-rag-survey-2026` (single-/multi-/graph- agent taxonomy) | https://arxiv.org/abs/2501.09136 |

### 3.H Products / industry references (cite if directly compared)

| # | Cite key | URL |
|---|---|---|
| 67 | `letta-2026` (MemGPT successor product) | https://www.letta.com/ |
| 68 | `zep-2026` (memory product, anchor opposite Pareto end) | https://www.getzep.com/ |
| 69 | `anthropic-prompt-cache-2024` (server-side cache) | https://www.anthropic.com/news/prompt-caching |
| 70 | `lmcache-2025` (KV cache layer) | https://lmcache.ai/tech_report.pdf |

---

## Tier 4 — Methodological inspirations (cited in §6 / Discussion / Acknowledgments)

These shape **how** CostRAG measures and reports, not what it does.

| # | Cite key | Why it's here | URL |
|---|---|---|---|
| 71 | **`stela-2026`** | Source of the absolute-not-ratio methodology, stage-tag context manager pattern, and JSONL usage-log discipline. Likely cite as "internal protocol design (anonymous)" in the anonymous-review version. | (internal) |
| 72 | **`rtk-2026`** | Source of the per-stage compression taxonomy (filter/group/truncate/dedupe), the `costrag analyze` CLI pattern, and tee-on-failure as a model for lazy materialization. | (internal) |

---

## Citation priority order (when forced to choose)

If page budget forces hard cuts, the **minimum viable citation set** for
the paper is the following 15 entries (the union of Tier 1 and the
must-cite parts of Tier 2):

1. `sarthi2024raptor` — RAPTOR
2. `xu2025amem` — A-MEM
3. `weller2024fail` — EACL 2024 RQ1 motivator
4. `lazygraphrag2024` — closest philosophical sibling
5. `maharana2024locomo` — LoCoMo benchmark
6. `mem0-2026` — cost comparator
7. `memmachine-2025` — cost comparator
8. `gao2022hyde` — answerability channel ancestor
9. `gospodinov2023doc2query-minus` — unfiltered expansion hurts
10. `hichunk2025` — closest tree-cost competitor
11. `planrag2024` — closest test-time planning competitor
12. `sok-agentic-rag-2026` — POMDP framing
13. `chen2023frugalgpt` — model-cascading classic
14. `agentic-plan-cache-2025` — closest SGT cousin
15. `packer2023memgpt` — memory line history

These 15 cover every claim in the abstract + every paragraph of §2.
Everything else is enrichment.

---

## Verification status

- ✅ URLs verified during 2025–2026 web search in the design discussion.
- ⚠ Future-dated arXiv IDs (e.g. `2604.*`, `2603.*`) reflect the
  May 2026 search snapshot; verify each via Semantic Scholar / arXiv
  search before camera-ready.
- For all entries, run the standard verification recipe:
  `curl -LH "Accept: application/x-bibtex" https://doi.org/<DOI>`
  to produce final BibTeX.

Last updated: 2026-05.
