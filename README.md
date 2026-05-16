# CostRAG

> **Cost-Stratified RAG: Free-Signal Gating and Demand-Driven Materialization for Long-Form Question Answering**
>
> CIKM 2026 Long Research Paper · Reference Implementation

CostRAG is a long-document and long-conversation RAG system that operationalizes a single design principle:

> **Every expensive LLM call should be gated by a cheap signal the pipeline has already produced.**

It implements two mechanisms — **SGT** (Score-Gated Termination) and **ADM** (Access-Driven Materialization) — and reports per-query cost in absolute dollars, not token ratios.

---

## What's distinctive

| | Existing memory/RAG systems | CostRAG |
|---|---|---|
| Cost metric | Ratio (e.g. "3× reduction") | **Absolute `$ / resolved query`** |
| Model assumption | Single-model pipeline | **Stage-stratified pricing tiers** |
| Read-side savings | None or generic caching | **SGT**: deterministic gate skips planner LLM on saturation/failure |
| Write-side savings | Eager metadata extraction | **ADM**: lazy materialization triggered by actual retrieval access |
| Methodology | Token totals | **Pre-registered predictions + per-stage attribution** |

---

## Quick start

```bash
git clone <repo>
cd costrag
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Smoke test
pytest tests/test_e2e_smoke.py -v

# Run E1 channel ablation (the first experiment that gates paper direction)
costrag run --config configs/e1_channel_ablation.yaml

# Analyze the resulting log
costrag analyze --log usage.log --by stage
costrag report --runs runs/ --figure pareto --out figures/pareto.pdf
```

---

## Repository structure

```
costrag/
├── core/              # Protocol layer — no LLM deps
├── index/             # Hybrid RAPTOR tree + A-MEM memory store
├── controller/        # TAME test-time controller with SGT prefilter
├── backends/          # LLM/embedder adapters + 2026 pricing table
├── instrumentation/   # JSONL token logging + cost attribution
├── data/              # Dataset loaders (LoCoMo, NarrativeQA, QASPER, QuALITY)
├── experiments/       # E1–E7 experiment scripts
├── configs/           # YAML experiment configs
└── tests/             # Unit + smoke tests
```

For the full design rationale, mechanisms, and experimental plan, see **[DESIGN.md](DESIGN.md)**.

---

## Key references

- The two mechanisms re-use free signals already produced by the pipeline. Inspirations: STELA's "second-use" KV cache primitives, RTK's per-command compression strategies, LazyGraphRAG's deferred-LLM indexing.
- Methodological commitment: report absolute tokens × stage-prices (not ratios). Why: ratios can be inflated by denominator choice; absolute $-cost cannot.
- The answerability channel from the existing Hybrid RAPTOR is conditional on E1's outcome. EACL 2024 Findings (Weller et al.) predict it adds noise to strong retrievers; CostRAG tests this prediction and acts accordingly.

---

## License

MIT (will finalize before paper submission).
