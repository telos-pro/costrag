<div align="center">

<img src="assets/logo.svg" alt="CostRAG" width="460">

### Gating and Materialization for Cost-Aware Long-Form RAG

<sub>CIKM 2026 Long Research Paper · Reference Implementation</sub>

[![paper](https://img.shields.io/badge/paper-abstract-6366f1)](../latex/abstract_only.pdf)
[![pre-registered](https://img.shields.io/badge/predicates-pre--registered-14b8a6)](costrag/experiments/prereg.py)
[![cost metric](https://img.shields.io/badge/cost-absolute%20%24%2Fquery-fbbf24)](METRICS.md)
[![license](https://img.shields.io/badge/license-MIT-64748b)](#license)

</div>

---

> ### Every expensive LLM call must be gated by a cheap signal the pipeline has already produced.

That is the whole of CostRAG. Two mechanisms — one on the read path, one on the
write path — apply it, and every saving is reported in **absolute dollars per
resolved query**, not in token ratios.

---

## Tokens have stopped tracking cost

By 2026, per-token prices span **two orders of magnitude**: a budget-tier token
is roughly **80× cheaper** than a balanced-tier one. A pipeline that counts
tokens is no longer counting money. Worse, the GPU-days that *corrective* and
*agentic* RAG spend training auxiliary evaluators never enter the headline
number at all.

Long-form RAG needs a **deployable** cost metric. CostRAG reports one — and then
shows how to move it.

| | Existing memory / RAG systems | **CostRAG** |
|---|---|---|
| Cost metric | Token ratio (e.g. "3× reduction") | **Absolute `$ / resolved query`** |
| Price model | Single-model pipeline | **Stage-stratified pricing tiers** |
| Read-side saving | None, or generic caching | **SGT** — a deterministic gate skips the planner LLM |
| Write-side saving | Eager metadata extraction | **ADM** — materialize only what is read |
| Auxiliary models | Trained evaluator / critic | **None** — one calibration constant |
| Methodology | Token totals, post-hoc | **5 predicates pre-registered as Python** |

---

## The two mechanisms

```
                 ┌──────────── READ PATH ────────────┐   ┌──── WRITE PATH ────┐

   query ─▶ retrieve ─▶ ╔═══════╗ ─▶ planner LLM ─▶ answer        note ─▶ store
            (3 channels) ║  SGT  ║      (gated)                          │
                         ╚═══════╝                                       │
   score distribution ───┘   skips the planner on                        │
   is free — already        saturation / clear failure          ╔═══════╗│
   produced by retrieval    spends it only on the   first read ─▶║  ADM  ║┘
                            genuinely ambiguous middle           ╚═══════╝
                                                          link-relation judgment
                                                          deferred until accessed
```

### 🔵 SGT — Score-Gated Termination · *read side*

Retrieval's own score distribution discloses how much to trust it — and that
distribution is **free**, already computed. The sharper a channel's top-of-list,
the more weight it earns in the fusion. The more decisively the resulting
frontier clusters, the more obvious the next action becomes *without* an LLM.

A deterministic gate spends the planner only on the genuinely ambiguous middle,
**replacing the trained evaluator of corrective and agentic RAG with one
calibration constant.**

### 🟢 ADM — Access-Driven Materialization · *write side*

A-MEM's link-relation judgment is the dominant write-side cost — and it is paid
eagerly, on every note, whether or not the note is ever read. ADM **defers that
judgment until first access**, so the system pays only for notes it actually
retrieves. This bends the write-side cost curve from **linear to sub-linear** in
memory size.

---

## Results

LoCoMo, full QA set (1,986 questions), `deepseek-v4-flash` backbone — every
system routed through the **same instrumented client**, so dollars are directly
comparable. Run `20260518-000644`; primary metric is LLM-judge accuracy (`gpt-5`,
temp 0).

| Method | Judge Acc | Overall F1 | $ / Query | LLM Latency / Q |
|---|:--:|:--:|:--:|:--:|
| naive-rag | 0.474 | 0.421 | $0.0001 | 1.4 s |
| hybrid-rag | 0.531 | 0.464 | $0.0001 | 0.8 s |
| A-MEM *(eager)* | 0.458 | 0.379 | $0.0015 | 19.8 s |
| MemGPT | 0.491 | 0.432 | $0.0002 | 3.9 s |
| MemoryBank | 0.488 | 0.404 | $0.0002 | 1.3 s |
| **CostRAG** | **0.554** | **0.460** | **$0.0008** | **10.3 s** |

**Against eager A-MEM** — the agentic-memory baseline CostRAG rebuilds — the two
mechanisms together deliver:

<div align="center">

| Judge accuracy | `$ / query` | LLM inference time |
|:--:|:--:|:--:|
| **+9.7 pts** (0.458 → 0.554) | **−47 %** ($0.0015 → $0.0008) | **−48 %** (19.8 s → 10.3 s) |

</div>

CostRAG is the top-scoring system on the run. The gap over the *strongest*
baseline is smaller and not yet statistically separated under both judges (see
[`runs/judge_sensitivity.md`](runs/judge_sensitivity.md)) — the decisive,
judge-robust win is over the eager memory baseline the method is designed to
improve. No auxiliary model was trained to produce any of these numbers.

---

## Methodology — what makes the numbers trustworthy

- **One harness, every system.** CostRAG and the three academic baselines
  (A-MEM, MemGPT, MemoryBank) run under one Ingest→Retrieve→Answer→Judge
  protocol — see [EVAL.md](EVAL.md).
- **One cost accounting for everyone.** Every system's LLM/embedding calls route
  through the same instrumented client, so absolute tokens and dollars are
  comparable for the baselines too.
- **No imported numbers.** Every figure in the paper comes from a run executed
  in this repo — nothing from another paper or a product page.
- **Pre-registered predicates.** Five predictions are committed *as Python*
  before any run ([`experiments/prereg.py`](costrag/experiments/prereg.py)) and
  audited afterward — in either direction.
- **Run vs. analysis decoupled.** A run emits JSONL; all tables and figures are
  pure post-processing. Re-pricing or re-judging never re-runs the pipeline.

---

## Quick start

```bash
git clone <repo> && cd costrag
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Smoke test
pytest tests/test_e2e_smoke.py -v

# Run the channel ablation that gates paper direction
costrag run --config configs/c7_full.yaml

# Analyze a run log — cost attributed per stage
costrag analyze --log usage.log --by stage
costrag report --runs runs/ --figure pareto --out figures/pareto.pdf
```

---

## Repository structure

```
costrag/
├── core/              # Protocol layer — pricing, budget, no LLM deps
├── index/             # Hybrid RAPTOR tree + A-MEM memory store
├── controller/        # CostRAG controller with the SGT prefilter
├── backends/          # LLM / embedder adapters + 2026 pricing table
├── instrumentation/   # JSONL token logging + per-stage cost attribution
├── eval/              # One harness: adapters, judge, metrics, runner, report
├── data/              # Dataset loaders (LoCoMo, NarrativeQA, QASPER, QuALITY)
├── experiments/       # E1–E7 scripts + pre-registered predicates
└── configs/           # YAML experiment configs (C1–C7)
```

## Documentation map

| Document | What it covers |
|---|---|
| [DESIGN.md](DESIGN.md) | Design rationale, the two mechanisms, full experimental plan |
| [ARCHITECTURE.md](ARCHITECTURE.md) | System architecture and module contracts |
| [EVAL.md](EVAL.md) | Evaluation subsystem — adapters, harness, judge protocol |
| [METRICS.md](METRICS.md) | Authoritative definition of every reported metric |
| [PLAYBOOK.md](PLAYBOOK.md) · [USER_GUIDE.md](USER_GUIDE.md) | Operational guides |
| [RELATED_WORK.md](RELATED_WORK.md) · [REFS.md](REFS.md) | Positioning and references |

---

## Citation

```bibtex
@inproceedings{wang2026costrag,
  title     = {CostRAG: Gating and Materialization for Cost-Aware Long-Form RAG},
  author    = {Wang, Zheng and Zhong, Hongtao and Guo, Shengjie
               and Huang, Gao and Song, Shiji},
  booktitle = {Proceedings of CIKM 2026},
  year      = {2026},
}
```

## License

MIT (finalized before paper submission).

<div align="center"><sub>The most expensive resource saved is the one the experiment never had to spend.</sub></div>
