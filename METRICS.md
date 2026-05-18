# CostRAG — Metrics Reference

> The single authoritative reference for **what every metric in the result
> tables means and how it is computed**. `EVAL.md` describes *how evaluation is
> built and run*; this file defines the *numbers*.
>
> Two cumulative tables are produced (one row per run):
> `runs/summary_table.md` (full, every metric) and `runs/summary_compact.md`
> (the narrow, paper-facing core view). Both are written by
> `costrag/experiments/_replay_common.py`.

---

## 1. Primary metric — LLM-judge accuracy

The pre-registered primary metric for LoCoMo (`EVAL.md` §5).

| Property | Value |
|---|---|
| Judge model | `gpt-5`, fixed (`costrag/eval/judge.py` `JUDGE_MODEL`) |
| Temperature | 0 — deterministic verdicts |
| Output | binary `correct` / `incorrect` per question |
| Caching | disk cache keyed by `hash(question, gold, prediction)`; re-runs / re-analysis never re-call the judge |
| Anti-self-preference | the judge model must differ from the system's generator; the runner asserts this |
| Errored / empty predictions | scored **incorrect without an LLM call** — counted, never dropped |

- **`Judge Acc`** — mean accuracy over **all** questions in the run (errored and
  empty predictions count as incorrect).
- **`Judge Acc 95%CI`** — bootstrap 95% confidence interval (`eval/stats.py`
  `bootstrap_ci`).
- Per-category columns (`Multi-Hop JAcc`, `Temporal JAcc`, …) — judge accuracy
  restricted to each LoCoMo QA category (full table only).
- The headline `ours − best baseline` gap uses a **paired** bootstrap CI over
  shared `qa_id`s (`headline_comparison`); a CI excluding 0 is significant.

**Judge cost is an evaluation expense, not a system cost** — judge LLM calls go
to a separate token log and are excluded from every system's `$/query`.

### 1a. Judge sensitivity analysis — `costrag/experiments/judge_sensitivity.py`

A single-judge headline metric invites the reviewer question *"would a
different judge rank the methods differently?"* `judge_sensitivity.py`
re-judges an already-answered run with a **second** judge model and writes
`runs/judge_sensitivity.md`:

| Reported | Definition |
|---|---|
| Inter-judge agreement | raw agreement + **Cohen's κ** (`eval/stats.py` `cohens_kappa`) between the primary and secondary judge, overall and per category |
| Per-method accuracy under each judge | the full method ranking recomputed with the secondary judge |
| Headline robustness | `ours − best baseline` gap under *each* judge, with a paired bootstrap 95% CI — the claim is **judge-robust** iff the gap stays significantly positive under both |

The analysis re-judges only (the answer pipeline is never re-run) and does
**not** mutate the run's result files — secondary verdicts live only in the
judge cache and in the report. Cohen's κ is labelled per Landis & Koch
(1977): ≤0.20 slight · ≤0.40 fair · ≤0.60 moderate · ≤0.80 substantial ·
>0.80 almost perfect.

---

## 2. Secondary quality metrics — `costrag/data/eval.py`

All return a float in `[0, 1]`. For multi-reference questions each metric is
computed against every reference and the **maximum** is taken. Text is
normalised SQuAD-style first: lowercase, drop articles (`a`/`an`/`the`), strip
punctuation, collapse whitespace.

| Column | Function | Definition |
|---|---|---|
| `Overall F1` | `token_f1` | word-level F1 (precision/recall over token multiset overlap) |
| `EM` | `exact_match` | 1.0 iff the normalised prediction equals a reference |
| `ROUGE-L` | `rouge_l` | longest-common-subsequence F-measure |
| `ROUGE-2` | `rouge_2` | bigram-overlap F-measure |
| `BERT-F1` | `bert_f1` | BERTScore F1; `-` when the optional `bert-score` package is absent |
| `SBERT-Sim` | `sbert_sim` | cosine similarity of SBERT embeddings (reuses the run's embedder) |

**Empty-prediction rule.** An empty prediction (or empty reference) scores
**0.0** on every metric. The textbook SQuAD rule returns 1.0 when both sides are
empty; CostRAG overrides this because LoCoMo has no explicit no-answer label, so
rewarding an empty answer would silently reward abstention.

**Errored rows are excluded from quality means.** A row whose runner *raised* is
not an answered-but-wrong answer; folding its F1=0 into the mean would understate
real quality. Errored rows are excluded from §2 means but still count as
incorrect for judge accuracy (§1). `summary_table.md` reports `Queries` /
`Scored` / `Error` counts so the denominators are explicit.

**Per-category token-F1 columns** (`Multi-Hop F1`, `Temporal F1`, …) — `Overall
F1` restricted to each LoCoMo QA category, over scored rows (full table only).
They serve two purposes: (1) a **deterministic cross-check** of the per-category
judge-accuracy (`… JAcc`) columns — if a judge column and its F1 column move
together, the judge is not behaving idiosyncratically on that category; (2) the
figures **directly comparable to A-MEM** (A-MEM's Table 6 reports per-category
F1 / BLEU-1). Note the denominators differ from the `JAcc` columns: per-category
F1 is over **scored** rows (errored excluded, per the rule above), while
per-category `JAcc` is over **all** rows (errored = incorrect).

---

## 3. Dollar cost — `costrag/instrumentation/attributor.py`

Every system (CostRAG and all baselines) routes its LLM/embedding calls through
one instrumented `LLMClient`, so absolute tokens and dollars are directly
comparable. Cost is summed from the run's token log via per-call pricing
(`costrag/core/budget.py` `cost_of_call`, pricing snapshot in
`backends/pricing.py`).

| Column | Meaning |
|---|---|
| `Cost $` | total dollars for the run (full table only) |
| `$/Query` | `Cost $ ÷ Queries` — the comparable per-question figure |

> **`Cost $` scales with run size** (conversations × questions) and is *not*
> comparable across runs of different sizes — it is a bookkeeping total. Use
> **`$/Query`** for any cross-method or cross-run comparison. The compact table
> keeps only `$/Query` for this reason. Judge dollars are excluded.

---

## 4. Time — `LLM Latency/Q (s)`

**Definition.** For one question, sum the wall-clock duration (`latency_ms` in
the token log) of every LLM API call made while answering it; then average that
sum over all questions in the run. Reported in seconds.

```
LLM Latency/Q (s) = ( Σ_calls latency_ms ) / 1000 / n_queries
```

**Why the old columns were removed.** The previous table had `LLM s` (the
run-cumulative sum of all in-call seconds) and `LLM s/Q`. `LLM s` scaled with
how much you ran — conversations × questions — so it measured the experiment's
size, not the method, and was meaningless across runs. It has been dropped.
Only the per-query figure, renamed `LLM Latency/Q (s)`, is kept.

**What it is and is not:**

- It **is** a per-query proxy for answer latency: calls *within* one question
  run sequentially, so their summed duration approximates that question's time.
- It is **not** end-to-end wall-clock for the whole run — conversations execute
  in parallel threads, so the run's real elapsed time is much shorter than the
  sum of these per-query latencies.
- It includes network round-trip time and depends on API-side load, so it is
  inherently noisier than token/dollar counts. Treat it as an order-of-magnitude
  latency signal, comparable **per query** across methods within one run.

---

## 5. Other full-table columns

| Column | Meaning |
|---|---|
| `Timestamp` | run id (`stamp`) |
| `Backbone` | generator/planner pricing tier (`gpt-4o-mini`, `deepseek`) |
| `Method` | system under test; the CostRAG pipeline shows as bold **CostRAG** |
| `Model` | concrete generator model |
| `L_max` | controller loop budget (CostRAG only; `0` for baselines) |
| `Queries` / `Scored` / `Abstain` / `Error` | question counts |
| `Results` | per-question results JSONL filename |

---

## 6. Full table vs. compact table

`summary_table.md` keeps **every** metric (31 columns) for the full audit trail.
`summary_compact.md` is the narrow companion for quick reading and paper drafts,
keeping only the core columns:

`Timestamp · Backbone · Method · Model · Judge Acc · Judge Acc 95%CI ·
Overall F1 · $/Query · LLM Latency/Q (s) · {Multi-Hop, Temporal, Open-Domain,
Adversarial} ROUGE-L`

The compact table carries per-category **ROUGE-L** for four LoCoMo categories
(Single-Hop is omitted to keep it narrow). In both tables the `Method` cell of
the CostRAG pipeline is rendered as a bold **CostRAG** so the proposed method's
row stands out.

---

## 7. Scope notes (review record)

- **Abstention is not evaluated on LoCoMo.** LoCoMo's adversarial questions are
  *answerable* (misleading phrasing, not unanswerability); the dataset contains
  no genuinely unanswerable questions. The controller's `ABSTAIN` gate stays as a
  safety mechanism but its value cannot be measured here (`EVAL.md` §5).
- **No imported numbers.** Every figure comes from a run executed in this repo;
  nothing is taken from another paper or product page.
- **Run vs. analysis are decoupled.** A run emits JSONL (results + token log);
  all tables are pure post-processing — re-pricing or re-judging never re-runs
  the pipeline.
