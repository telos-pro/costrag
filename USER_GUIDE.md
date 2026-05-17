# CostRAG — Experiment User Guide

Operational guide for running the LoCoMo head-to-head comparison
(`compare_methods.py`). For the research design see [DESIGN.md](DESIGN.md);
for the evaluation spec see [EVAL.md](EVAL.md).

---

## 1. What this runs

One harness compares **6 QA methods** on **LoCoMo** under one protocol, one
metric set, and one cost accounting:

| Method | What it is |
|---|---|
| `naive-rag` | Dense (embedding-only) top-k retrieval + generation |
| `hybrid-rag` | Two-channel (semantic + keyword) retriever, no controller |
| `amem` | A-MEM agentic memory |
| `memgpt` | MemGPT paged-virtual-context memory |
| `memorybank` | MemoryBank hierarchical summarized memory |
| `ours` | Full CostRAG controller pipeline |

Dataset: bundled **`locomo10`** — 10 conversations, **1986 QA**, per category
`{1 Multi-Hop: 282, 2 Temporal: 321, 3 Open-Domain: 96, 4 Single-Hop: 841, 5 Adversarial: 446}`.

Every method's LLM calls go through one instrumented client, so absolute
tokens, dollars and latency are directly comparable.

---

## 2. Setup

```bash
cd costrag
source .venv/bin/activate          # the project venv
```

`.env` must hold the keys for whatever you run:

```
OPENAI_API_KEY=sk-...              # needed for OpenAI backbones AND the judge
DEEPSEEK_API_KEY=sk-...            # needed for DeepSeek backbones
```

---

## 3. Backbones (`--backbone`)

The backbone is the generator/planner model. Pick a pricing tier:

| `--backbone` | API model | Endpoint | Key | Tier |
|---|---|---|---|---|
| `gpt-4o-mini` | gpt-4o-mini | OpenAI | `OPENAI_API_KEY` | budget |
| `gpt-4o` | gpt-4o | OpenAI | `OPENAI_API_KEY` | balanced |
| `deepseek` | deepseek-chat (V3.2) | api.deepseek.com | `DEEPSEEK_API_KEY` | budget |
| `deepseek-v4-flash` | deepseek-v4-flash | api.deepseek.com | `DEEPSEEK_API_KEY` | budget |
| `deepseek-v4-pro` | deepseek-v4-pro | api.deepseek.com | `DEEPSEEK_API_KEY` | balanced |

DeepSeek V4 backbones run in **Non-Thinking mode** (forced via the API
`thinking` toggle) so token counts reflect the non-reasoning regime.

---

## 4. The judge

LoCoMo's **primary metric is LLM-judge accuracy** (`EVAL.md` §5).

- **Judge model**: `gpt-5`, `reasoning_effort=low` — fixed across every
  backbone and run (anti-self-preference: the judge is never a backbone).
- **Cached on disk**: `runs/compare/judge_cache.jsonl`, keyed by
  `(judge_model, question, gold, prediction)`. Re-runs never re-judge a
  cached triple; identical predictions across methods are judged once.
- **Judge $ is excluded** from every system's `$/query` (its own token log).
- Runs in a **separate phase after all answering** — fully decoupled.

---

## 5. Quick start

**Smoke test** (a few cents — 1 conversation, 5 QA, all methods):

```bash
python -m costrag.experiments.compare_methods \
    --conv-index 8 --turn-limit 30 --qa-limit 5
```

A truncated run (`--qa-limit` / `--turn-limit` / `--conv-index` / `--limit`)
is treated as a smoke test: its summary is written **locally** under `--out`,
never appended to the canonical `runs/summary_table.md`.

**Full run** for one backbone (all 10 conversations):

```bash
caffeinate python -m costrag.experiments.compare_methods --backbone gpt-4o-mini
```

`caffeinate` keeps macOS awake for the duration.

---

## 6. Recommended workflow — decoupled answer / judge

The answering phase is fast; the judge phase is slow and rate-limited
(see §9). Run them as two resumable steps, per backbone:

```bash
# 1) Answer only (resumable; skips the judge phase)
caffeinate python -m costrag.experiments.compare_methods \
    --backbone deepseek-v4-flash --predict-only

# 2) Judge + report (resumable; re-run until fully judged)
caffeinate python -m costrag.experiments.compare_methods \
    --backbone deepseek-v4-flash --judge-only --judge-workers 16
```

Run all backbones you need, then collect `runs/summary_table.md`.

---

## 7. Resuming

- `--resume` skips `(method, conversation)` units already complete.
- `--judge-only` re-judges only verdicts still missing (cache fills the rest).
- **With `--resume` or `--judge-only` and no `--stamp`**, the most recent run
  of that backbone is **auto-detected** — you do not type a stamp.
- Pass `--stamp <id>` explicitly only to continue a specific older run.

```bash
# auto-continues this backbone's latest run
python -m costrag.experiments.compare_methods --backbone deepseek-v4-pro --resume
```

A killed or crashed run loses nothing: per-unit answer files and judge
verdicts are flushed to disk continuously. Just re-run with `--resume` /
`--judge-only`.

---

## 8. Key flags

| Flag | Default | Purpose |
|---|---|---|
| `--backbone` | `gpt-4o-mini` | Generator/planner model (§3) |
| `--methods` | all 6 | Comma-separated subset |
| `--conv-index` | — (all 10) | Run only these conversations, e.g. `3,8` |
| `--limit` | — | Cap number of conversations |
| `--qa-limit` / `--turn-limit` | — | Cap QA / turns per conversation (smoke) |
| `--workers` | `0` → auto `min(units,16)` | Parallel (method×conv) units |
| `--judge-workers` | `6` | Parallel judge calls (raise to 16 — see §9) |
| `--stamp` | new timestamp | Run id; auto-detected with `--resume` |
| `--resume` | off | Skip completed answer units |
| `--predict-only` | off | Answer only, skip judging |
| `--judge-only` | off | Judge only, skip answering |
| `--l-max` | `3` | Controller loop budget (`ours`) |
| `--top-k` | `10` | Retrieval top-k |
| `--out` | `runs/compare` | Output directory |

`--predict-only` and `--judge-only` are mutually exclusive.

---

## 9. Rate limits & timing

**Answering** — parallelism is `(method × conversation)` = up to 60 units.
The OpenAI client retries transient failures (timeouts, 5xx, 429) up to 8×
with jittered backoff, honouring the `Retry-After` header. If a backbone
backed by OpenAI gets sustained 429s, lower `--workers` (e.g. `4`).

**Judging** — the binding limit is the judge's **TPD** (tokens per day).
With `gpt-5` at ~243 tokens/judge-call:

| Scope | Calls | Tokens | vs 1.5M TPD |
|---|---|---|---|
| 1 method | 1 986 | ~0.5M | fits in a day |
| 1 backbone (6 methods) | 11 916 | ~2.9M | ~2 days |
| 3 backbones | 35 748 | ~8.7M | ~6 days |

`TPM` (500k) and `RPM` (500) are not the bottleneck — `--judge-workers 16`
is safe. When the daily token cap is hit, those judge calls fail gracefully:
the rows get `judge_correct=None`, are excluded from accuracy, and a printed
warning tells you to re-run `--judge-only` (the next day) to fill them in.

---

## 10. Outputs

All under `runs/compare/` (or `--out`):

| File | Content |
|---|---|
| `results-{method}-c{conv}-{stamp}.jsonl` | Per-unit answers + deterministic metrics |
| `usage-{method}-c{conv}-{stamp}.jsonl` | Per-unit token log |
| `results-{method}-{stamp}.jsonl` | Merged per-method results **with judge verdicts** |
| `usage-{method}-{stamp}.jsonl` | Merged per-method token log |
| `usage-judge-{stamp}.jsonl` | Judge token log (cost reported separately) |
| `judge_cache.jsonl` | Persistent verdict cache |

Summary tables (full runs only):

- `runs/summary_table.md` — one row per (backbone, method): judge accuracy
  + 95% CI, per-category judge accuracy, secondary metrics (token-F1,
  ROUGE, BERT-F1, SBERT), cost, latency.
- `runs/summary_compact.md` — narrow paper-facing view.

The console report per method prints **judge accuracy + bootstrap 95% CI**
(primary), per-category breakdown, secondary metrics, cost; and a headline
`ours − best baseline` paired-difference CI.

---

## 11. Metrics

| Metric | Role |
|---|---|
| **LLM-judge accuracy** | **Primary** — overall + per-category, 95% bootstrap CI |
| token-F1, exact-match, ROUGE-L/2, BERT-F1, SBERT-sim | Secondary |
| `$/query`, tokens, LLM latency | Cost accounting (judge $ excluded) |

Headline claim is reported as a **paired bootstrap CI** of
`ours − best baseline` judge accuracy; a CI excluding 0 is significant at 95%.

---

## 12. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `--resume` redid everything | Old behaviour needed `--stamp`. Now auto-detected — just `--resume`. |
| Many `RateLimitError 429` while answering | Lower `--workers`; don't run multiple OpenAI backbones at once. |
| Run crashed in the judge phase | Fixed — judge failures no longer crash the run. Re-run `--judge-only`. |
| `N rows un-judged` warning | Judge calls hit the daily cap. Re-run `--judge-only` later; cache fills the gaps. |
| `backbone X needs $KEY` | Add the key to `.env`. |
| `Judge model gpt-5 equals the system generator` | The backbone collides with the judge — should not happen with the current backbone set. |

---

## 13. Reproduce the full study

```bash
for BB in gpt-4o-mini gpt-4o deepseek-v4-flash deepseek-v4-pro; do
  caffeinate python -m costrag.experiments.compare_methods --backbone "$BB" --predict-only
done
# then, per backbone (re-run daily until fully judged):
for BB in gpt-4o-mini gpt-4o deepseek-v4-flash deepseek-v4-pro; do
  caffeinate python -m costrag.experiments.compare_methods \
      --backbone "$BB" --judge-only --judge-workers 16
done
```

Final results land in `runs/summary_table.md` and `runs/summary_compact.md`.
