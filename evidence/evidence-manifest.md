# WSDM 2027 evidence manifest

## Current revised-method evidence (2026-08-22)

These artifacts use standard RRF (`k0=60`) and the state-only gate.
The paper's semantic configuration names map to legacy artifact fields as
Neither/SGT only/ADM only/Both = `C4`/`C5`/`C6`/`C7`, and its continuous
gate labels G1/G2/G3 map to legacy trace IDs `R1`/`R4`/`R5`. They
supersede the archived predecessor evidence below. SHA-256
digests are frozen in `paper/revised-artifact-hashes.sha256`.

| Evaluation | Artifact root | Rows | Errors | Headline result |
|---|---|---:|---:|---|
| LoCoMo C4--C7, Flash | `costrag/runs/ablation/rrf-state-locomo-full-20260820/` | 7,944 | 0 | C7 vs C4: cost -14.8%; history-macro F1 +.0024, 95% CI [-.0047, .0107] |
| LoCoMo reviewer controls | `costrag/runs/ablation/reviewer-controls-locomo-full-20260822/` | 3,972 | 0 | C7 vs Bootstrap: planner calls -4.5%, F1 +.0071 [-.0015, .0170]; C7 vs No links: F1 +.0155 [.0018, .0292] |
| LoCoMo C7, Pro | `costrag/runs/ablation/rrf-state-locomo-pro-20260820-retry2/` | 1,986 | 0 | F1 .3921; cost $16.5180 |
| LoCoMo C7, GPT-4o-mini | `costrag/runs/ablation/rrf-state-locomo-gpt4omini-20260820-retry2/` | 1,986 | 0 | F1 .4133; cost $1.7595 |
| LoCoMo systems, GPT-5.6 Luna | `costrag/runs/compare/rrf-state-locomo-gpt56-luna-none-20260821/` | 11,916 | 0 | CostRAG vs A-MEM: F1 .4580 vs .3935; JAcc .5398 vs .4622; cost $2.1361 vs $6.9720 |
| MemoryAgentBench C4--C7 | `costrag/runs/memoryagentbench/rrf-state-mab-{330q-shortmid,140q-long}-20260820-retry1/` | 1,880 | 0 | C7 vs C4: cost -64.7%; history-macro F1 +.0063, 95% CI [-.0065, .0195] |
| MemoryAgentBench No links | `costrag/runs/memoryagentbench/reviewer-controls-mab-{330q-shortmid,140q-long}-20260822/` | 470 | 0 | C7 vs No links: F1 +.0453 [.0217, .0715]; JAcc +.0424 [.0150, .0735] |
| NarrativeQA SGT on/off | `costrag/runs/longdoc/rrf-state-narrativeqa-300-s2027-20260821/` | 600 | 0 | cost -5.6%; ROUGE-L +.0002, document-clustered 95% CI [-.0044, .0047]; median latency -7.9% |
| QuALITY SGT on/off | `costrag/runs/longdoc/rrf-state-quality-300-s2027-20260821/` | 600 | 0 | cost -7.7%; accuracy .7600 in both cells; median latency -26.5% |
| Long-document Bootstrap controls | same roots as preceding two rows | 600 | 0 | Full SGT vs Bootstrap: planner calls -4.6%/-4.7%; quality differences unresolved; cost direction mixed |

The revised LoCoMo C7 F1 gaps over the strongest academic baseline on the
common valid QA set are +.0573 [.0319, .0859] on Flash, +.0642 [.0398,
.0873] on Pro, and +.0753 [.0580, .0954] on GPT-4o-mini. The corresponding
JAcc gaps are +.0901 [.0635, .1170], +.0802 [.0495, .1115], and +.0720
[.0483, .1007]. The frozen report is
`costrag/runs/compare/locomo_common_set.md`; it joins the revised C7 files to
the restored baseline files and uses a paired conversation-clustered bootstrap
(1,000 resamples, seed 0). Its SHA-256 digest is included in
`paper/revised-artifact-hashes.sha256`.

The GPT-5.6 Luna extension completes 1,986 questions for each of Naive-RAG,
Hybrid-RAG, A-MEM, MemGPT, MemoryBank, and CostRAG with zero runner errors.
GPT-5 judging is complete for A-MEM, MemoryBank, and CostRAG. CostRAG uses
30.64% of A-MEM's prediction cost ($2.1361/$6.9720) while improving F1 by
.0645 [conversation-clustered 95% CI .0484, .0790] and JAcc by .0775 [.0523,
.1000]. Relative to A-MEM, its F1/JAcc differences are +.0519/+.0461 on
multi-hop, +.0875/+.1215 on temporal, +.0519/+.1250 on open-domain, and
+.1349/+.1463 on single-hop; adversarial reverses to -.0742/-.0740. The F1
interval is positive in all four non-adversarial categories. The multi-hop
JAcc interval crosses zero; temporal, open-domain, and single-hop do not.
Against the strongest judged baseline, MemoryBank, the overall F1 difference
is +.0449 [.0248, .0610], whereas the JAcc difference +.0181 [-.0087, .0450]
is statistically unresolved.

The earlier C7 runner reported malformed `judge_links` JSON through warnings
but did not persist the aggregate counter. The new reviewer-control runner
writes per-unit `diagnostics-*.json` sidecars. The Bootstrap control records
123 malformed responses over 4,126 materializations (3.0%); the conservative
`unrelated` fallback is included in end-to-end outputs and costs.

### Current long-document protocol and results

With seed 2027, each condition samples 30 documents and 10 questions per
document. SGT on/off shares all 300 QA IDs, RAPTOR trees, embeddings, backbone,
and loop budget. Query cost excludes one-time tree construction.

| Dataset | Quality off -> on | Paired difference (95% document-clustered CI) | Planner calls/q | Query cost | LLM latency/q |
|---|---:|---:|---:|---:|---:|
| NarrativeQA | ROUGE-L .2123 -> .2125 | +.0002 [-.0044, .0047] | 2.96 -> 1.87 | $.2136 -> $.2015 | 2.65s -> 2.44s |
| QuALITY | Accuracy .7600 -> .7600 | .0000 [.0000, .0000] | 2.98 -> 1.89 | $.1578 -> $.1456 | 2.73s -> 2.01s |

Latency is the median of complete per-query LLM time; no calls are removed.
Raw off/on means are 4.83s/2.65s for NarrativeQA and 2.81s/4.17s for QuALITY.
The slower raw cell in each dataset contains a roughly 633-second
provider-retry tail, retained in the JSONL and all other statistics.

The 600 paired queries contain zero errors and zero abstentions. Median latency
falls on both datasets, alongside transferable cost and call-count savings.

The added Bootstrap condition applies only the native first read. Relative to
it, full SGT removes 27/587 NarrativeQA planner calls (4.6%) and 28/595
QuALITY calls (4.7%). Full-minus-Bootstrap quality is -.00155 ROUGE-L
[-.00755, .00342] and -.00333 accuracy [-.0100, .0000]. Query cost changes
from $.2032 to $.2133 on NarrativeQA and $.1483 to $.1456 on QuALITY, so the
increment beyond G1 has no consistent cost direction.

## Archived predecessor evidence

Frozen on 2026-08-14 (Asia/Shanghai). This file separates claims backed by
row-level artifacts from claims currently recoverable only from the prior paper
or console logs.

## Code state

- Repository: `costrag/`
- Branch: `feature/method-comparison`
- Evidence commit: `8341c5edfd2f231fa7461b67dd20f8e4fe856b56`
- Worktree was clean after this commit; 83 offline tests passed.
- Backbone: `deepseek-v4-flash`, non-thinking mode.
- Planner and generator decoding: temperature 0.
- Embedder: `all-MiniLM-L6-v2`; RAPTOR source:
  `${COSTRAG_RAPTOR_ROOT}`.

## Formal long-document protocol

Each condition uses the first 10 scorable questions from each of the first 10
documents, capped at 100 questions. SGT on/off shares the same documents, QA
IDs, tree cache, embedder, controller budget, and generator. Query cost excludes
one-time RAPTOR tree construction.

```text
python -m costrag.experiments.longdoc_eval \
  --dataset {quality,narrativeqa} \
  --backbone deepseek-v4-flash \
  --limit 10 --qa-limit 10 --query-limit 100 \
  --sgt {off,on} \
  --stamp wsdm-main-t0-20260814 \
  --raptor-root "${COSTRAG_RAPTOR_ROOT}"
```

## Frozen long-document results

| Dataset | QA/docs | QA-ID SHA-256 | Document chars (min--max) |
|---|---:|---|---:|
| NarrativeQA | 100/10 | `2f3c1928a43ff9c0372ef88388bf249e7b9def372f3220198a18502a87ef1a50` | 54,078--1,264,436 |
| QuALITY | 100/10 | `10f953aa6ed3be6c1fdf091b057af86e276c3bc2d52bdcfd554b5c6a2607e451` | 16,548--29,468 |

| Dataset | Primary quality off -> on | Paired difference (95% bootstrap CI) | Planner calls/q | 100-query cost | LLM latency/q | Index cost (off run) |
|---|---:|---:|---:|---:|---:|---:|
| NarrativeQA | ROUGE-L .1572 -> .1630 | +.0059 [-.0086, .0239] | 2.95 -> 1.01 | $.0637 -> $.0545 | 3.20s -> 1.47s | $.1626 |
| QuALITY | Accuracy .7200 -> .7200 | .0000 [.0000, .0000] | 2.98 -> .99 | $.0550 -> $.0419 | 2.64s -> 1.49s | $.0104 |

All four conditions contain 100 scored rows, zero errors, and zero abstentions.
The result supports quality preservation with fewer planner calls; it does not
support an SGT quality-improvement claim. Per-query costs are the table values
divided by 100 (for example, NarrativeQA off is $0.000637/query).

### Artifact hashes

All paths below are relative to `costrag/`.

| Artifact | SHA-256 |
|---|---|
| `runs/longdoc/wsdm-main-t0-20260814/results-narrativeqa-sgt-off.jsonl` | `43160298aa68d405426ebbb103941eb556d14fcc1ec2970e67010c14e2d1d968` |
| `runs/longdoc/wsdm-main-t0-20260814/results-narrativeqa-sgt-on.jsonl` | `b9a7c4e3e00c0a1b3d04cc6a6e859242d29c4d601b25270dc7fdbaec4d140376` |
| `runs/longdoc/wsdm-main-t0-20260814/results-quality-sgt-off.jsonl` | `ab41d70984539fcd6ebc327b5432b9319efebafe41cbe5a29795404e3607465e` |
| `runs/longdoc/wsdm-main-t0-20260814/results-quality-sgt-on.jsonl` | `a0044e0a61ba94e880f4573c07c387ca2b9d3cb8120772c39cdcbb925d1ce1ff` |
| `runs/longdoc/wsdm-main-t0-20260814/usage-narrativeqa-sgt-off.jsonl` | `67ccc0382c7fd8ae699327720df9e21b9bf070b2dbe9b449074cec9a5276ecfc` |
| `runs/longdoc/wsdm-main-t0-20260814/usage-narrativeqa-sgt-on.jsonl` | `264e999af7ddd1ab5009bdbdd833ab418b5de21966247fcf3ae3ef14c33e3917` |
| `runs/longdoc/wsdm-main-t0-20260814/usage-quality-sgt-off.jsonl` | `f94ea135186c00f3c3341af8410929ae891769a53d4eb82198fd4658a931708e` |
| `runs/longdoc/wsdm-main-t0-20260814/usage-quality-sgt-on.jsonl` | `bf41d7782eb0fcd876f4301254754bc728c3ee47de9b40495e9c8f2f7448c036` |

## Archived predecessor LoCoMo evidence audit

The row-level results and usage logs behind the main LoCoMo table were restored
from the archived experiment store into `costrag/runs/compare/restored/`.
Individual SHA-256 values are frozen in `locomo-artifact-hashes.sha256`.

| Backbone | Restored run | Common valid QA IDs |
|---|---|---:|
| DeepSeek-V4-Flash | `deepseek-v4-flash-20260518-090852` | 1,986 |
| DeepSeek-V4-Pro | `deepseek-v4-pro-20260519-094609` | 1,347 |
| GPT-4o-mini | `gpt-4o-mini-20260522-104345` | 1,986 |

The common set is the intersection of QA IDs for CostRAG, A-MEM, MemGPT, and
MemoryBank after excluding runner errors and invalid judge verdicts. On these
sets, CostRAG's paired gap over the strongest baseline is:

| Backbone | JAcc gap [95% CI] | F1 gap [95% CI] |
|---|---:|---:|
| DeepSeek-V4-Flash | +.0665 [.0428, .0886] | +.0591 [.0406, .0764] |
| DeepSeek-V4-Pro | +.0453 [.0208, .0698] | +.0497 [.0294, .0699] |
| GPT-4o-mini | +.0624 [.0403, .0861] | +.0692 [.0517, .0875] |

All six intervals exclude zero. The analysis is reproducible with
`scripts/analyze_locomo_common_set.py` at the evidence commit above.

For the two fully completed full-set cost comparisons, CostRAG costs
$1.55 versus A-MEM's $2.90 on DeepSeek-V4-Flash (53.4% as much) while
raising F1 from .252 to .315. On GPT-4o-mini, CostRAG costs $1.76 versus
$4.63 (38.0% as much) while raising F1 from .292 to .413. The paper therefore
uses the exact ``38%'' statement rather than rounding this result to one third.

The isolated mechanism run is preserved in
`costrag/runs/compare/ablate_sgt_adm_20260523-231041.log`:

| Cell | SGT | ADM | JAcc | F1 | Total cost |
|---|---|---|---:|---:|---:|
| C4 | off | off | .4084 | .3198 | $1.8821 |
| C5 | on | off | .3993 | .3156 | $1.6940 |
| C6 | off | on | .4053 | .3200 | $1.7032 |
| C7 | on | on | .4240 | .3138 | $1.5130 |

Relative to C4, SGT alone saves 10.0% cost with -0.42 F1 points, while
ADM alone saves 9.5% cost with +0.02 F1 points. C7 is the independent
same-protocol rerun `wsdm-c7-legacy-t07-20260814`: 1,986 judged rows, zero
errors/abstentions, 1,977 planner calls over 5,949 rounds. With the other gate
enabled, SGT saves 11.2% and ADM saves 10.7%; the cost interaction is
-$0.0021, indicating nearly additive savings. The F1 interaction is -0.20
points. These interactions are point estimates, not paired intervals, because
the C4--C6 row-level files are unavailable.

## Audit boundary

The archived files named `results-ours-c7.jsonl` were conversation-7 shards,
not the missing ablation cell; they were not used. The new C7 result, usage,
and judge logs are included in `locomo-artifact-hashes.sha256`. A paired 2x2
interaction would still require rerunning C4--C6 or recovering their row-level
files, so the paper reports only the point interaction.

## MemoryAgentBench cross-dataset full-mechanism evidence

Frozen on 2026-08-15. The official local snapshot contains Accurate Retrieval
(EventQA) and Conflict Resolution (FactConsolidation). Eighteen benchmark
conditions collapse to nine independent history clusters because EventQA's
65K/131K variants share book prefixes and each FactConsolidation single-/multi-
hop pair shares a context. Bootstrap resampling therefore operates on the five
books plus four FactConsolidation sizes, keeping correlated variants together.

The two formal stamps cover 470 query-condition evaluations per C4--C7 cell:

| Stamp | Conditions | Questions/cell | Predictions | Errors |
|---|---:|---:|---:|---:|
| `mab-330q-shortmid-20260815` | 11 | 330 | 1,320 | 0 |
| `mab-140q-long-20260815` | 7 | 140 | 560 | 0 |

```text
.venv/bin/python scripts/ablate_sgt_adm.py \
  --dataset-name memoryagentbench --dataset data/memoryagentbench \
  --source-prefixes mab_eventqa_65536,mab_factconsolidation_sh_6k,mab_factconsolidation_mh_6k,mab_factconsolidation_sh_32k,mab_factconsolidation_mh_32k,mab_factconsolidation_sh_64k,mab_factconsolidation_mh_64k \
  --chunk-chars 1800 --qa-limit 30 --configs c4,c5,c6,c7 \
  --backbone deepseek-v4-flash --out runs/memoryagentbench \
  --stamp mab-330q-shortmid-20260815

.venv/bin/python scripts/ablate_sgt_adm.py \
  --dataset-name memoryagentbench --dataset data/memoryagentbench \
  --source-prefixes mab_eventqa_131072,mab_factconsolidation_sh_262k,mab_factconsolidation_mh_262k \
  --chunk-chars 1800 --qa-limit 20 --configs c4,c5,c6,c7 \
  --backbone deepseek-v4-flash --out runs/memoryagentbench \
  --stamp mab-140q-long-20260815

.venv/bin/python -m costrag.experiments.memoryagentbench_analysis \
  runs/memoryagentbench/mab-330q-shortmid-20260815 \
  runs/memoryagentbench/mab-140q-long-20260815 \
  --out runs/memoryagentbench/mab-combined-470q-20260815
```

| Cell | JAcc | History-macro JAcc | F1 | Total cost |
|---|---:|---:|---:|---:|
| C4 (neither) | .5872 | .6035 | .5848 | $4.1302 |
| C5 (SGT) | .5809 | .5980 | .5836 | $4.0418 |
| C6 (ADM) | .5894 | .6054 | .5878 | $1.6610 |
| C7 (both) | .6021 | .6181 | .6008 | $2.0615 |

C7 costs 50.1% less than C4. Its paired history-cluster difference is +.0146
JAcc [95% CI .0002, .0300] and +.0159 F1 [.0054, .0288]. Given SGT, ADM
adds +.0202 JAcc [.0033, .0356] and +.0165 F1 [.0011, .0332]. The result is
task-conditional: EventQA improves from .928 to .956 JAcc (+.028 [.012,
.040]), whereas FactConsolidation remains near .20 and C7--C4 crosses zero.

### MemoryAgentBench artifact hashes

All paths are relative to `costrag/`.

| Artifact | SHA-256 |
|---|---|
| `data/memoryagentbench/Accurate_Retrieval.parquet` | `56c3cd80fb6731a3e53cd1a6be3148f54df60ff2d290ee50e28f8acebf9655c1` |
| `data/memoryagentbench/Conflict_Resolution.parquet` | `24d5c3f09ce0ce15625cb9f8a98f44f0d864ca6c94d7b4ad04eb697ca3a5ff45` |
| `runs/memoryagentbench/mab-330q-shortmid-20260815/results-ours-c4.jsonl` | `a6c75a4816bebfc800d48820fb8bd6ba6cdb9f245f728ecba4876c0bdd1a4ad9` |
| `runs/memoryagentbench/mab-330q-shortmid-20260815/results-ours-c5.jsonl` | `5c54853c3f09001347a4ecc7f48031cefdf03a64a87e4339e0c333c4b55f939c` |
| `runs/memoryagentbench/mab-330q-shortmid-20260815/results-ours-c6.jsonl` | `32fa4bb4cb1ab5a97af7d4acb2e4509a4fdefbbc29f1c94b8e1666b5b91004cb` |
| `runs/memoryagentbench/mab-330q-shortmid-20260815/results-ours-c7.jsonl` | `3b9e64c6dbc8fb05867ec1839f556c2904e376b814f075930e60fd642535facd` |
| `runs/memoryagentbench/mab-330q-shortmid-20260815/usage-ours-c4.jsonl` | `1710874c5983eac1215ff9c0c680106fbb5ef42a55d492e9932be23f60da3336` |
| `runs/memoryagentbench/mab-330q-shortmid-20260815/usage-ours-c5.jsonl` | `dfe1c40970b99de97dd95ba6362395846981a9a502b47b6fe244a1ce3450029d` |
| `runs/memoryagentbench/mab-330q-shortmid-20260815/usage-ours-c6.jsonl` | `65a4875aff370e0bce8de177686ab2deb22df16ec59fa0ef1ecef20aeb9b8b4b` |
| `runs/memoryagentbench/mab-330q-shortmid-20260815/usage-ours-c7.jsonl` | `771316d750355a59862c62874ad6e70bd1813308b8e373984762c6e7972efe32` |
| `runs/memoryagentbench/mab-330q-shortmid-20260815/usage-judge.jsonl` | `2aeb80c2219d28a216482f1e762f0e3727c9ca07175c611c47c4e2c1b069cf64` |
| `runs/memoryagentbench/mab-140q-long-20260815/results-ours-c4.jsonl` | `128d81f5d5720e3cc58b1667350df1b02c0baf96ab9ad2cb8b1dcde0364fb458` |
| `runs/memoryagentbench/mab-140q-long-20260815/results-ours-c5.jsonl` | `c02c59bcbe782f7eb630b330083e81407a95fa8997a0c34ed646667243df81a9` |
| `runs/memoryagentbench/mab-140q-long-20260815/results-ours-c6.jsonl` | `6fa74a6861a9fc400d50d59a703e5997efb9e2695e4f0391d9785063bc0da960` |
| `runs/memoryagentbench/mab-140q-long-20260815/results-ours-c7.jsonl` | `76f71facc37cba781e7c4a3beb1f34a4ecc0d19d42f9e63f11962b3a7a467040` |
| `runs/memoryagentbench/mab-140q-long-20260815/usage-ours-c4.jsonl` | `4a1385e865b9f2a46456ce7c5b89ed28345923fad9de25e0a4556aa6351c3b1c` |
| `runs/memoryagentbench/mab-140q-long-20260815/usage-ours-c5.jsonl` | `785f9cd2eaac7e774b8e9478aff0d40f023f4f0bc0ffb92c4ec15661f25d0bf0` |
| `runs/memoryagentbench/mab-140q-long-20260815/usage-ours-c6.jsonl` | `806c8ac86ef374fcd00cbd13a84a6bc787c6694064f81d68dc85101185fe81a1` |
| `runs/memoryagentbench/mab-140q-long-20260815/usage-ours-c7.jsonl` | `a4bfb63f4574c02c8cc015ef035ed74d40b1147e5bc7117b10bf0a1a0f47ea29` |
| `runs/memoryagentbench/mab-140q-long-20260815/usage-judge.jsonl` | `454cf4f40b72eefd05aa2e79ede092e73fdda63a5bdf86c08eb8c3fcc59a5a55` |
| `runs/memoryagentbench/mab-combined-470q-20260815/cluster-bootstrap-judge_correct.md` | `56237a0ce1337f4f4d7d9014d100f6980d1e252a672c5e87d441531d5d3dd578` |
| `runs/memoryagentbench/mab-combined-470q-20260815/cluster-bootstrap-token_f1.md` | `3ae48b3d24ba5de904d10c632729073bdc73ce618a66d30e86f9c75417afcbc9` |
| `runs/memoryagentbench/mab-combined-470q-20260815/cluster-bootstrap-judge_correct-mab_eventqa.md` | `2815b4324b2eac106b208fb24e5231e5a766dc585d4f0ec63236a96b6d231d4e` |
| `runs/memoryagentbench/mab-combined-470q-20260815/cluster-bootstrap-judge_correct-mab_factconsolidation.md` | `dc7450cc3286e5e718cc5bcb2de3833cc3499bc4dfd59ed360e478546a920529` |

The public dataset directory is git-ignored. Loader, runner, analysis, and test
changes are present in the `costrag/` working tree but are not committed by this
handoff.
