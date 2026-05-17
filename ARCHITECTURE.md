# CostRAG 架构与代码实现文档

> 版本: 2026-05-16 快照 · 对应代码 commit: `costrag/` 当前 working tree
> 用途: 长期可查阅的 single source of truth，覆盖设计理念 → 模块边界 → 关键算法 → 数据流 → 扩展点 → 当前实现状态。

---

## 0. 一句话定位

CostRAG 是一个面向**长文档 / 长对话 QA** 的 RAG 参考实现，核心命题是：

> **每一次昂贵的 LLM 调用，都必须由 pipeline 已经产生的某个"廉价信号"来 gate。**

它把成本叙事从 token 比例 (`3× reduction`) 切换到**绝对美元/可解析问题** (`$ / resolved query`)，并通过两个机制把"廉价信号"变成可执行的工程对象：

| 机制 | 缩写 | 攻击的成本端 | 廉价信号 | 被门控的昂贵动作 |
|---|---|---|---|---|
| Score-Gated Termination | **SGT** | 读侧 (planner / generator) | 二通道 min-fusion 分数分布 | CostRAG 控制器的 planner LLM 调用 |
| Access-Driven Materialization | **ADM** | 写侧 (memory note 构建) | 节点访问 / `READ_DEPTH` 命中 | A-MEM link-relation judgment |

---

## 1. 顶层模块图

```
                          ┌──────────────────────┐
                          │   configs/*.yaml     │  实验配置 (C1/C2/C3/C7…)
                          └──────────┬───────────┘
                                     │
                                     ▼
   ┌─────────────────────────────────────────────────────────────────────┐
   │                       costrag.experiments                          │
   │   e1_channel_ablation · replay_locomo · prereg (5 条预测谓词)       │
   └─────────┬─────────────────────────────────────────────┬─────────────┘
             │                                             │
             ▼                                             ▼
   ┌─────────────────────┐                       ┌─────────────────────┐
   │  costrag.controller │  ◀── 控制器主循环 ───▶ │   costrag.index     │
   │  CostRAG loop       │                       │   Tree + MemStore   │
   │  ├ ScoreGate (SGT)  │                       │   ├ retriever (P0!) │
   │  ├ Planner (LLM)    │                       │   └ materialize     │
   │  └ guards           │                       └─────────────────────┘
   └─────────┬───────────┘                                 │
             │                                             │
             ▼                                             ▼
   ┌─────────────────────────────────────────────────────────────────────┐
   │                          costrag.core                              │
   │  types · score (min-fusion) · gate (R1–R5) · budget · trajectory   │
   └──────────────────────────────────┬──────────────────────────────────┘
                                      │
                                      ▼
   ┌─────────────────────────────────────────────────────────────────────┐
   │                        costrag.backends                            │
   │  LLMClient 抽象 + MockLLMClient + pricing 表 + ModelTier 分层       │
   └──────────────────────────────────┬──────────────────────────────────┘
                                      │
                                      ▼
   ┌─────────────────────────────────────────────────────────────────────┐
   │                     costrag.instrumentation                        │
   │  stage_tag · TokenLog (JSONL) · attributor · reports               │
   └─────────────────────────────────────────────────────────────────────┘
```

设计上有一条**自下而上的依赖单向规则**：

`instrumentation → backends → core → controller/index → experiments → CLI`

`core` 之下完全无 LLM 依赖，只在保留纯函数与 dataclass，因此 SGT/ADM 等机制可以脱离任何模型在毫秒级单测中跑通。

---

## 2. 各模块详细职责

### 2.1 `costrag.core` — 协议层 (无 LLM)

| 文件 | 职责 | 关键导出 |
|---|---|---|
| `types.py` | 全部数据契约 (dataclass / Enum) | `TreeNode`, `MemoryNote`, `ChannelScore`, `Action`, `GateDecision`, `NodeState` |
| `score.py` | 通道融合数学 | `min_fusion`, `softmin_fusion`, `normalize_per_query`, `weakest_channel_agreement` |
| `gate.py` | SGT 5 条规则 + per-query 阈值标定 | `ScoreGate`, `GateHistory` |
| `budget.py` | tokens × prices → 美元 | `cost_of_call`, `StageBudget`, `QueryBudget`, `aggregate_records`, `dollars_per_resolved` |
| `trajectory.py` | 控制器轨迹 JSON-serializable | `TrajectoryStep`, `Trajectory` |

**设计意图**: 任何**机制**(SGT/ADM/cost 计量) 必须在这一层可用纯单测验证。具体到代码:

- `ChannelScore` v0.2 只剩两个字段 `s_sem, s_kw` (旧版的 `s_ans` 已被砍掉，对齐 EACL2024 expansion 对强 retriever 反而有害的发现)。
- `MemoryNote` 唯一的 lazy 字段是 `links: Optional[dict[str, str]]`，由 ADM 驱动从 `LIGHTWEIGHT → MATERIALIZED` 一次性翻转。
- `TreeNode` 不再带 lazy 字段 (旧版的 `questions/hit_count` 已与 answerability 通道一起被砍)。

### 2.2 `costrag.backends` — LLM/embedder 适配 + 价格表

抽象 `LLMClient.call()` 是 **final** 的 (子类只能覆写 `_raw_call`)。这是 CostRAG 的关键不变量:

> 任何 LLM 调用都**无法绕过** `TokenLog.append()` 与当前 `stage_tag`。

`ModelTier` 把 2026 模型空间分 5 档:
`FRONTIER_REASONING / FRONTIER_BALANCED / BUDGET / OPEN_HOSTED / FREE`。
按 stage 静态分配 (planner/generator → balanced; summary/qgen/link_judge → budget) 是 FrugalGPT 的"跨异构 stage 静态级联"版。

### 2.3 `costrag.instrumentation` — 决定论文一切数字的可信度

设计哲学: **报告与执行解耦**。每次 LLM 调用写一行 JSONL，所有 $ / token 报表都是从 JSONL 离线产生:

```json
{
  "timestamp": 1715750400.123,
  "query_id": "locomo10_q42",
  "stage": "planner",
  "model": "claude-sonnet-4-6",
  "tier": "frontier_balanced",
  "tokens_in": 1850,
  "tokens_out": 320,
  "latency_ms": 1240.5,
  "mechanism_tags": ["SGT_fall_through_R5"]
}
```

由此自动派生:

1. **Re-pricing without re-running**: 价格表改了，重读 log 即可得新成本，无需重跑实验。
2. **Cross-experiment 可比性**: 任意两次实验的 JSONL 并排即可对比。
3. **机制归因**: `mechanism_tags` 让 attributor 直接回答 "这笔钱本来能被 SGT 省掉吗？"。

关键 API:

- `stage_tag(name)` / `query_context(qid)`: 线程局部上下文管理器，可重入嵌套。
- `attributor.summary(records, resolved)`: 计算 `dollars_per_resolved` 等头条指标。

### 2.4 `costrag.controller` — CostRAG 控制器主循环 + SGT 前置过滤

控制器每轮做四件事:

1. 询问 `ScoreGate` 当前是否"显而易见"。
2. 如显然 → 直接执行 gate 选的 Action，**不调 planner**。
3. 否则 → 调 `Planner.choose()` (打 `mechanism_tags=["SGT_fall_through_R5"]`)。
4. `guards.enforce_invariants()` 兜底两条硬约束。

`guards` 的两条硬约束:

- `FINAL_ANSWER` 且 `X = ∅` → 强制 `READ_BREADTH` (不允许空证据生成)。
- `rounds_remaining ≤ 0` → 有证据则 `FINAL_ANSWER`，无证据则 `ABSTAIN`。

### 2.5 `costrag.index` — Hybrid RAPTOR 树 + A-MEM 记忆

设计上有两类 index 共享 lifecycle:

- **TreeIndex**: 多层 RAPTOR 摘要，叶为 chunk、上层为 LLM summary。无 lazy 字段 (v0.2)。
- **MemoryStore**: A-MEM 风格 note，写时只存 embedding/keywords/cosine candidates；`links` 在 `READ_DEPTH` 首次命中时由 LLM judge 一次性物化。

> **当前状态**: 仅 `materialize.py` (异步队列 stub) 与 `__init__.py` (docstring) 落地。`retriever.py` / `tree.py` / `memory.py` **尚未实现**，是阻塞 E1 与 LoCoMo 实验的 P0 缺口。

### 2.6 `costrag.experiments` — 7 个实验脚本 + pre-registration

- `e1_channel_ablation.py`: 决定砍不砍 answerability 通道的 gating 实验 (当前是 placeholder, 使用 MockLLM)。
- `replay_locomo.py`: LoCoMo 端到端 (NotImplementedError)。
- `prereg.py`: 5 条 pre-registered 预测谓词 (F1–F5)，论文跑完后用 `verify(results)` 输出 pass/fail。

5 条预测对照:

| ID | 文字 | 谓词大意 |
|---|---|---|
| F1 | NarrativeQA 上 `sem+kw` ROUGE-1 与 `sem+ans+kw` 差 ≤ 1pt | 决定砍 answerability |
| F2 | LoCoMo + Sonnet 4.6 上 SGT 减 ≥40% planner 调用且 F1 损失 < 1pt | SGT 头条 |
| F3 | LoCoMo 上 ADM 减 ≥60% 写侧 token 且暖 cache 后 F1 损失 < 1pt | ADM 头条 |
| F4 | $ 口径下 SGT 节省 > ADM 节省 | $ 与 token 口径方向相反 |
| F5 | gpt-4o-mini 上 SGT 比 Sonnet 触发更激进 | 弱模型 / 弱信号互补 |

### 2.7 `costrag.data` — 数据集 loader + 评测

- `eval.py`: 真实 `token_f1` / `exact_match` / `rouge_l` (LCS 实现) 三个指标。
- 各 dataset loader (LoCoMo / NarrativeQA / QASPER / QuALITY) 仍是 stub。

### 2.8 `costrag.cli` — 用户入口

```
costrag run --config configs/c7_full.yaml
costrag analyze --log runs/.../usage.jsonl --by stage|mechanism|all
costrag report --runs runs/ --figure pareto --out figures/pareto.pdf
```

`run` 当前仅打印日志，调用真正落在 `costrag.experiments.*` 各模块直接的 `__main__`。`report` 与 `pareto_figure` 仍是 stub。

---

## 3. 关键算法

### 3.1 Min-fusion (DESIGN §3.1)

```python
s(q, v) = min(s_sem(q, v), s_kw(q, v))
```

为什么不是加权和? 加权和允许**某单一通道凭高分掩盖另一通道的低分**。在长文档 QA 中证据需要同时满足多个性质，**合取式 (min) 的入口比析取式 (sum) 更稳定**。

QuALITY-style 短判决证据题型上 min-fusion **会回退** (旧 paper Table 4：57.0 → 53.5)，这是 §7.3 中说的 honest boundary case，论文应直说而非隐藏。

`softmin_fusion(score, tau)` 是 D1 future work 的 budget-aware 旋钮：`tau=0` 退化为严格 min，`tau→∞` 趋于算术平均。当前 main experiments 一律用 `tau=0`。

### 3.2 SGT 五条规则 (DESIGN §3.3)

每轮控制器循环开始时先调 `ScoreGate.decide(c_t, history, thresholds)`。按优先级:

| 规则 | 触发条件 | 输出 Action | 原因 |
|---|---|---|---|
| **R1** Cold start | `round == 1 and not has_evidence` | `READ_BREADTH` | 第一轮必须先取证 |
| **R2** Saturation | top-k 全部 ≥ θ_high 且 weakest-channel agreement ≥ 0.8 | `FINAL_ANSWER` | 已饱和，再读不增信 |
| **R3** Failure | sorted[0] < θ_low 且 `consecutive_failures ≥ 1` | `ABSTAIN`；否则 `READ_BREADTH` | 二连败放弃 |
| **R4** Forced depth | 上轮是 breadth 且现轮出现 ≥ θ_high 高分 | `READ_DEPTH` | 顺势深读 |
| **R5** Ambiguous | 以上都不命中 | (decisive=False) | 必须调 planner |

**阈值如何来? per-query 标定**:

```
θ_high, θ_low = mean(C_0) ± α · std(C_0)
```

其中 `C_0` 是 round-1 候选池的 min-fusion 分布，`α` 默认 1.5 是 SGT 唯一新增超参，E2 做敏感性分析。

这套 per-query 标定是 SGT 区别于 CRAG 的核心：**CRAG 训练了一个评估器，CostRAG 说明这个评估器不必要——分数分布本身就是评估器**。

### 3.3 ADM 状态机 (DESIGN §4)

```
                      ┌──── on_read_depth ─── (一次 LLM judge_links)
                      │
LIGHTWEIGHT ─────────▶ MATERIALIZED          (links 字段从 None 变成 dict)
                      │
                      └──── tree 节点无此触发 (v0.2)
```

- 写路径只产生 cheap 字段：text / time / embedding / keywords / cosine `candidates`。
- 不预生成 link relations (这本是 A-MEM 写侧的 token 大头)。
- 读路径上，控制器执行 `READ_DEPTH` 选中 frontier 中某个 note 时调 `judge_links()`，把 `{candidate_id: relation_type}` 一次性写回并固化。
- 后续命中直接复用，零额外 LLM。

**关键诚实性**: 这个机制等价于 LazyGraphRAG 的 "defer-to-query-time"，但**新颖性不是 laziness**，而是 **access-frequency amortization** —— 物化结果在整个 session 内跨 query 缓存，而 LazyGraphRAG 每次 query 都重算。

### 3.4 $-Cost 头条指标 (DESIGN §2)

```python
$/resolved = Σ_q cost(q) / |{q : answer(q) is correct}|
```

注意分母只算**答对**的，分子算**所有**调用费 (含答错的)。这阻止了把"故意答错贵 query"游戏化指标。

```python
cost_of_call(model, t_in, t_out) =
    t_in/1e6 * PRICING[model]["in"] + t_out/1e6 * PRICING[model]["out"]
```

`PRICING` 表里 23 个 2026 模型，跨档位价差**两个数量级**：Frontier output $25–75 / 1M tokens vs Budget output $0.28 / 1M tokens (≈ 89×–150×)。这就是为什么"按 token 度量"与"按 $ 度量"会得出**优先级相反**的结论 (写侧 ADM vs 读侧 SGT)。

---

## 4. 数据流 (一个 query 的完整生命周期)

```
                       │ user query q
                       ▼
   ┌─────────────────────────────────┐
   │  query_context(qid)              │ ← thread-local，所有 log 自动带 qid
   │   stage_tag("retrieval_bootstrap")│
   │     HybridBootstrap(M, q)         │ → C_0 = [(node_id, ChannelScore), …]
   │   end                             │
   └─────────┬───────────────────────┘
             │
             ▼
   ┌─────────────────────────────────┐
   │  ScoreGate.calibrate(C_0)        │ → (θ_high, θ_low)  ← per-query
   └─────────┬───────────────────────┘
             │  history.has_evidence = False
             ▼
   for t in 1..L_max:
     ┌─────────────────────────────────────┐
     │ ScoreGate.decide(C_t, history, θ)    │  ← 纯函数，免费
     ├─ R1/R2/R3/R4 命中: action 已定        │
     └─ R5: 调 Planner.choose() (+stage_tag) │
                         │
                         ▼
     ┌─────────────────────────────────────┐
     │ guards.enforce_invariants(action)    │  ← 兜底
     └─────────────────┬───────────────────┘
                       ▼
     execute(action):
       READ_BREADTH:   重新检索 → 更新 C_{t+1}
       READ_DEPTH:     沿 frontier 深读
                         ├ tree:   读取 children (无 LLM)
                         └ memory: 若 note 是 LIGHTWEIGHT → judge_links() (ADM 触发，stage_tag="link_judge")
       FINAL_ANSWER:   stage_tag("generator") → llm.generate(q, X)
       ABSTAIN:        立即终止
     ┌─────────────────────────────────────┐
     │ trajectory.log_step(round, ...)      │  ← 审计
     └─────────────────┬───────────────────┘
   end-for
                       │
                       ▼
   ┌─────────────────────────────────┐
   │ TokenLog.append(CallRecord)      │  ← 每次 LLM call 自动写一行 JSONL
   └─────────────────────────────────┘
```

所有 LLM call 在 `LLMClient.call()` 内自动捕获 `current_stage_tag()` + `current_query_id()` + `mechanism_tags`，写一行 JSONL。控制器逻辑无需关心日志。

---

## 5. 配置 schema (`configs/c7_full.yaml`)

| 字段 | 类型 | 默认 | 说明 |
|---|---|---|---|
| `channels.semantic` | bool | `true` | 总是开 |
| `channels.keyword` | bool | `true` | E1 决定 |
| `channels.answerability` | bool | `false` | E1 决定；若开启则配合 `adm.enable_questions` |
| `sgt.enabled` | bool | `true` | C5/C7 开；C0–C4 关 |
| `sgt.alpha` | float | `1.5` | 阈值 = mean ± α·std；唯一新增超参 |
| `sgt.k_topk` | int | `10` | 饱和判断 top-k |
| `sgt.weakest_agreement_threshold` | float | `0.8` | R2 触发的弱通道一致率门槛 |
| `adm.enabled` | bool | `true` | C6/C7 开 |
| `adm.k_mat` | int | `2` | 旧版 TreeNode question 物化阈值 (v0.2 已不用) |
| `adm.enable_links` | bool | `true` | memory 链接 lazy 化总开关 |
| `index.shortlist_n` | int | `100` | 二阶段检索的中间候选规模 |
| `index.retrieve_k` | int | `10` | 最终 frontier 大小 |
| `controller.l_max` | int | `3` | 控制器最大轮数 |
| `models.{stage}` | str | 见 `model_assignment_default.yaml` | stage→model 静态分配 |
| `logging.token_log_path` | path | `runs/${experiment_id}/usage.jsonl` | JSONL 日志路径 |
| `seed` | int | `42` | 复现 |

C1–C3 是消融配置 (RAPTOR / Hybrid-3ch / Hybrid-2ch)，C7 是完整 CostRAG headline 配置。

---

## 6. 测试矩阵

| 测试 | 覆盖 | 状态 |
|---|---|---|
| `test_score.py` | min/softmin fusion · per-query normalize · weakest agreement | ⚠ 引用旧 3-channel `s_ans`，与当前 `ChannelScore` 不一致 |
| `test_gate.py` | R1–R5 各自触发 · calibrate · 空 C_0 退化 | ⚠ 引用 `s_ans=...`，需更新 |
| `test_budget.py` | `cost_of_call` · `aggregate_records` · `dollars_per_resolved` | ⚠ 依赖未恢复的 `costrag.backends.pricing` |
| `test_lifecycle.py` | ADM scheduler 的 hit_count/judge 触发 | ✗ 依赖未恢复的 `costrag.core.lifecycle.MaterializationScheduler` |
| `test_instrumentation.py` | stage_tag 嵌套 · TokenLog round-trip | ✅ 当前可跑 |
| `test_e2e_smoke.py` | MockLLM 走完 3 query × 2 stage 的 pipeline | ⚠ 依赖 `cost_of` 与 `backends.pricing` |

E2E smoke 是基线契约：mock 跑通即证明 stage_tag / TokenLog / attributor 端到端 plumbing 健全。

---

## 7. 当前实现状态 (诚实清单)

按 DESIGN §9 路线图 Week-by-Week 对照实际代码:

### ✅ 已实现且经测试
- `core.types / score / gate / budget / trajectory` 全部 (gate 5 条规则 + per-query 标定 100% 完成)。
- `instrumentation.stage_tag / token_log / attributor.summary` 全部。
- `backends.base.LLMClient` 抽象 + `MockLLMClient` + `backends.tier.ModelTier`。
- `data.eval`: F1 / EM / ROUGE-L 真实实现。
- `experiments.prereg`: 5 条预测谓词可验证 (假设有 results dict 时)。
- `configs/`: C1 / C2 / C3 / C7 + 默认 stage→model 分配。

### ⚠ 重要遗留 (v0.2 refactor in progress)
- **broken imports**: 以下文件被 `__init__.py` 引用但源码不存在 (只剩 stale `.pyc`):
  - `core/lifecycle.py` (ADM scheduler) — 被 `core/__init__.py` 与顶层 `costrag/__init__.py` import
  - `backends/pricing.py` (价格表 + `cost_of`) — 被 `backends/__init__.py`、`core/budget.py`、`backends/base.py`、`instrumentation/attributor.py` import
  - `controller/actions.py` 与 `controller/loop.py` — 被 `controller/__init__.py` import
  - `index/{base,tree,memory}.py` — `__init__.py` 是 docstring stub
- **answerability 已从 `ChannelScore` 砍掉** (`s_sem, s_kw` only)，但 `test_score.py` / `test_gate.py` 仍写 `s_ans=...`，3 个旧 yaml (`c2_hybrid_3ch`、`c1_raptor`) 仍设 `answerability: true`。

### ✗ 尚未开始 (E1 阻塞项 = P0)
- `index/tree.py`：RAPTOR 树构建 + collapsed-tree retrieve。
- `index/memory.py`：A-MEM 风格 MemoryStore + cosine candidate 维护。
- `index/retriever.py`：`cheap_shortlist(q) → shortlist_N` + `score_shortlist(q, shortlist) → ChannelScore[]`。
- 真实 LLM backend：`openai_client.py` / `deepseek_client.py` / `anthropic_client.py` / `local_client.py` / `embedder.py` 全部待写。
- 4 个 dataset loader (LoCoMo / NarrativeQA / QASPER / QuALITY)。
- 实验脚本：E2–E7 不存在；`e1` 仅 MockLLM placeholder；`replay_locomo` 抛 NotImplementedError。
- `reports.pareto_figure` + CLI `report` 子命令。

### 工程建议 (按优先级)
1. **恢复 stale imports**: 复活 `pricing.py` (从旧 `.pyc` 或 idea-summary 表反推) 与 `lifecycle.py`，否则 `import costrag` 直接报错。
2. **统一 `ChannelScore` 与测试**：v0.2 决定砍掉 `s_ans`，那么测试与旧 yaml 必须同步。建议把 3-channel 旧测试归档到 `tests/v01_3channel/`，并对 `ChannelScore.s_ans` 写一条 deprecation 注释。
3. **P0 关键路径**：tree 构建 + retriever + 真实 embedder + 至少一个 dataset loader，否则 E1 永远跑不起来 (此即 design-gap-analysis.md "风险 1：关键路径倒置")。
4. **A-MEM memory evolution 政策**：DESIGN §4.4 对 A-MEM 第 (v) 步 evolution 沉默，必须显式表态：延迟、保留、还是取消。否则 baseline 不忠实，ADM 引入混杂变量。
5. **F3 与 §4.4 自相矛盾**：F3 预测 ≥60% 写侧 token 减，但 §4.4 只延迟 link judge (≈44%)，必须把 informativeness gating 默认开启或下调到 ~45%。

---

## 8. 扩展点 (How to add a new …)

### 加一个新 LLM 后端
1. `costrag/backends/<vendor>_client.py` 中继承 `LLMClient`，**只**实现 `_raw_call(prompt, **kwargs) → (text, Usage)`。不要碰 `call()`。
2. 在 `pricing.PRICING` 加 `{model_id: {"in": $/1M, "out": $/1M, "tier": ModelTier.XXX}}`。
3. 真实 token 计数: 优先用 API 返回的 usage，不要自己估。

### 加一个新 gate 规则
1. `core/gate.py` `ScoreGate.decide()` 内按优先级插入。
2. 用清晰的 `reason="R{N}_{tag}"` 命名，attributor 按 `reason.split("_")[0]` 聚合。
3. 必须**纯函数** (无 I/O、无 LLM)，否则违反 SGT 的"廉价信号"承诺。
4. 在 `tests/test_gate.py` 加触发 + 边界单测。

### 加一个新 stage
1. 在调用 LLM 处 `with stage_tag("my_new_stage"):` 包裹。
2. 在 `configs/.../models.my_new_stage` 加 stage→model 分配。
3. `attributor.by_stage` 自动归类，无需改 attributor。

### 加一个新机制 (e.g. M4 写侧压缩)
1. 在调用前 `kwargs["_mechanism_tags"] = ["M4_compression"]`，`base.py:call()` 会写入 JSONL。
2. `attributor.by_mechanism` 自动出归因表。
3. 在 `prereg.py` 增加预测谓词。

### 加一个新 dataset
1. `data/<dataset>.py` 中实现 `load() → Iterator[(query_id, query_text, gold_answers)]`。
2. 在实验脚本中 import；`eval.py` 已提供 F1/EM/ROUGE-L 即用。

---

## 9. 与论文章节的映射

| 论文章节 | 实现代码 |
|---|---|
| §3.1 通道融合 | `core/score.py:min_fusion` |
| §3.3 SGT 规则 R1–R5 | `core/gate.py:ScoreGate.decide` |
| §3.4 阈值标定 | `core/gate.py:ScoreGate.calibrate` |
| §4.1 MemoryNote 结构 | `core/types.py:MemoryNote` |
| §4.2 lifecycle | `core/types.py:NodeState` + (待恢复) `core/lifecycle.py` |
| §4.3 触发器 | (待恢复) `MaterializationScheduler.on_read_depth` |
| §5.1 cost 度量 | `core/budget.py:dollars_per_resolved` |
| §5.2 stage-tag 协议 | `instrumentation/stage_tag.py` |
| §5.3 JSONL 记录 | `instrumentation/token_log.py:CallRecord` |
| §6.1 实验配置 | `configs/c{1,2,3,7}.yaml` |
| §6.2 pre-registered 预测 | `experiments/prereg.py:PREDICTIONS` |
| §6.3 E1 channel ablation | `experiments/e1_channel_ablation.py` |
| §6.4 LoCoMo replay | `experiments/replay_locomo.py` |

---

## 10. 一句话设计哲学复盘

CostRAG 的所有结构都服务于**一个不变量**:

> **No LLM call escapes cost logging, and no cost-relevant decision escapes a free-signal gate.**

- 第一句靠 `LLMClient.call()` 的 final + `stage_tag` 上下文管理器保障。
- 第二句靠 `ScoreGate` 与 `MaterializationScheduler` (待恢复) 把"已产生的廉价信号"作为 gate 的输入。

这两条不变量**单独**都不算新颖；CostRAG 的贡献是把它们组合成一个端到端可测量的协议，并由 `prereg.py` 强制兑现承诺。
