# CostRAG 用户 Playbook

> 从"为什么要用"到"今天就能跑通"再到"如何避坑"的端到端用户手册。
> 适合：刚接触 CostRAG 的研究者、把它当 baseline 复现的同行评审、想接入到生产 RAG 栈的工程师。
> 配套阅读: `README.md` (项目门面)、`ARCHITECTURE.md` (代码视角)、`docs/idea-summary.md` (设计动机)。

---

## 0. 5 分钟速览

```
心智模型：CostRAG = 二通道 Hybrid RAPTOR 检索 + CostRAG 控制器 + 两个"免费信号"机制 (SGT/ADM)

   一句话价值：把 RAG 的成本叙事从「token 比例」改写为「美元 / 可解析问题」，
              再用 SGT 砍读侧 planner 调用、用 ADM 把写侧 LLM 调用延后到首次访问。

   一句话适用：长文档 QA、长对话 memory、需要把成本写进 SLA 的部署场景。

   一句话不适用：短判决证据 (QuALITY 风格)；planner 能力弱的小模型；
              query 量极少 (ADM 摊销跑不起来)。
```

---

## 1. 理念设计 — 为什么是 CostRAG (而不是 X)

### 1.1 我们要解决什么问题

现有 memory/RAG 系统在"性能 vs 成本"上的报告存在三个系统性瑕疵:

1. **报相对比例**: "比 Mem0 少 80%"、"GraphRAG 的 0.1%"。但**分母可以选**，比例就能游戏化。
2. **假设单一模型**: 把"5,000 tokens"当成单一价格量。事实上 2026 模型空间跨档位价差 **89×–150×**，token 计量与 $ 计量会得出方向**相反**的优先级。
3. **机制写侧偏置**: 大部分论文聚焦写时 metadata 抽取与 link 判定，但按 $ 算，**planner + generator 才是 82% 的成本**。

CostRAG 同时回应这三点:

| 问题 | CostRAG 的回应 |
|---|---|
| 比例可游戏化 | 头条指标改为 `$ / resolved query` (绝对) |
| 单一模型假设 | 按 stage 分配模型，**5 档** ModelTier + 真实 2026 价格表 |
| 偏写侧 | **SGT** 专门攻击读侧 planner 调用；ADM 配合写侧 |

### 1.2 两个机制的核心论点

```
                    ┌──────────────────────────────────────────┐
                    │   设计原则                                │
                    │   每次昂贵 LLM 调用必须由 pipeline         │
                    │   已经产生的「廉价信号」 gate              │
                    └──────────────┬───────────────────────────┘
                                   │
              ┌────────────────────┴────────────────────┐
              ▼                                         ▼
   ┌────────────────────────┐                ┌────────────────────────┐
   │  SGT (读侧)             │                │  ADM (写侧)             │
   │  廉价信号: min-fusion   │                │  廉价信号: 节点访问 +   │
   │  分数分布 + per-query   │                │  READ_DEPTH 命中事件   │
   │  阈值                   │                │                        │
   │  门控: planner LLM 调用 │                │  门控: link_judge LLM  │
   │  期望节省: ~50% planner │                │  期望节省: ~70% 写侧   │
   │  ≈ -17% 总美元         │                │  LLM ≈ ADM 暖 cache 后  │
   └────────────────────────┘                │  build time → RAPTOR    │
                                             └────────────────────────┘
```

### 1.3 与同类工作的边界

| 你听过的工作 | 它做什么 | 与 CostRAG 的关系 |
|---|---|---|
| RAPTOR | 递归摘要树 + collapsed-tree top-k | CostRAG 复用拓扑；新增 keyword 通道与 min-fusion |
| A-MEM | Zettelkasten 风格 note + link 演化 | CostRAG 复用 note schema，但把 link judge 改成 lazy (ADM) |
| LazyGraphRAG | 索引期零 LLM、查询期再算 | 哲学同源；CostRAG 的不同点是 **跨 query 摊销** 而非每 query 重算 |
| CRAG | 训练一个轻量评估器对检索打分 | CostRAG 论证: **不需要训练**——min-fusion 分数本身就是评估器 |
| Mem0 / MemMachine | 写侧极致 token 优化 | 在 **token** 口径上它们可能赢；在 **$ 口径** 上 CostRAG 通过 SGT 拿回主动权 |
| FrugalGPT | 单任务级联模型升级 | 正交可组合；CostRAG 是跨 stage 静态级联，FrugalGPT 是单 stage 动态级联 |

### 1.4 何时不要用 CostRAG

诚实分界:

- **短判决证据题型 (QuALITY)**：min-fusion 反而稀释单一决定性 span，旧 paper 实验 57.0 → 53.5 印证。
- **planner 能力弱 (gpt-4o-mini)**：SGT 触发更激进，但 controller 的 R5 兜底调用质量下降，整体收益小。
- **query 量 < 100**：ADM 暖 cache 摊销跑不起来，反而吃 cold-start 惩罚。

---

## 2. 安装流程

### 2.1 准备环境

最低硬性要求:
- Python 3.10+
- 至少一个可用的 LLM API key (OpenAI / Anthropic / DeepSeek 任选)
- 至少一个 embedder (默认 `openai-text-embedding-3-small`)

推荐操作系统: macOS 14+ / Ubuntu 22.04+。Windows 通过 WSL2 也行。

### 2.2 三种安装路径

#### 路径 A — 从 git 拉源码 (推荐，研究者首选)
```bash
git clone <repo-url> cikm2026
cd cikm2026/costrag

python -m venv .venv
source .venv/bin/activate

pip install -e ".[dev]"

# 烟雾测试 (无任何 LLM 依赖)
pytest tests/test_e2e_smoke.py -v
```

#### 路径 B — 仅用作 baseline (评审者 / 复现者)
```bash
# 只装运行时依赖
pip install -e .

# 跑既有 JSONL log 的分析器
costrag analyze --log path/to/usage.jsonl --by stage
```

#### 路径 C — 当库 import (工程接入)
```bash
pip install -e .
```
```python
from costrag.core.gate import ScoreGate, GateHistory
from costrag.instrumentation import TokenLog, stage_tag, query_context
```

### 2.3 配置 API key

CostRAG 不强制 key 来源，但**强烈建议**统一走环境变量:

```bash
# ~/.zshrc 或 ~/.bashrc
export OPENAI_API_KEY=sk-...
export ANTHROPIC_API_KEY=sk-ant-...
export DEEPSEEK_API_KEY=...
# 可选：openrouter / together / fireworks
```

CostRAG 默认的 stage→model 分配 (见 `configs/model_assignment_default.yaml`) 用到三家:

| stage | 默认 model | 需要的 key |
|---|---|---|
| `summary` / `metadata` / `qgen` / `link_judge` | `deepseek-v3-2` | `DEEPSEEK_API_KEY` |
| `planner` / `generator` | `claude-sonnet-4-6` | `ANTHROPIC_API_KEY` |
| `embedder` | `openai-text-embedding-3-small` | `OPENAI_API_KEY` |

如果你只有一家 key，可在 `configs/your_run.yaml` 的 `models.*` 字段统一改成那家的 model id。

### 2.4 验证安装

```bash
# 1. 单元测试 (无网络)
pytest tests/ -v -k "not lifecycle and not budget"
# 注：lifecycle / budget 测试在 v0.2 refactor 期间会失败 (见 ARCHITECTURE.md §7)

# 2. 端到端 smoke (用 MockLLM，无 token 消耗)
pytest tests/test_e2e_smoke.py -v

# 3. CLI 自检
costrag --help
costrag analyze --help
```

期望输出: `test_smoke_log_pipeline` PASSED，CLI 帮助文本正常。

### 2.5 安装故障排查

| 症状 | 原因 | 处理 |
|---|---|---|
| `ImportError: cannot import name 'lifecycle'` | v0.2 refactor 期 stale import | 临时把 `costrag/__init__.py` 中 `lifecycle` 那一行注释掉，或拉取最新 commit |
| `KeyError: 'claude-sonnet-4-6' in PRICING` | `pricing.py` 未恢复 (.pyc 残留) | 见 ARCHITECTURE.md §7 工程建议 #1 |
| `pytest` 报 `AttributeError: s_ans` | `ChannelScore` 已砍 answerability，老测试未更新 | 跳过 `test_score.py::TestMinFusion::test_all_three_channels` 等老测试 |
| 端到端 smoke OK 但实验脚本报错 | `index/` 与 dataset loader 未实现 | 这是当前已知阻塞项；先用 MockLLM 走通 plumbing |

---

## 3. 配置与运行

### 3.1 选哪个 config?

| 你想做 | 用 |
|---|---|
| 复现 RAPTOR baseline | `configs/c1_raptor.yaml` |
| 复现旧 paper 3-channel hybrid | `configs/c2_hybrid_3ch.yaml` |
| CostRAG 2-channel without 机制 | `configs/c3_hybrid_2ch.yaml` |
| CostRAG 完整 (SGT + ADM) headline | `configs/c7_full.yaml` |

C4 / C5 / C6 是 SGT-only / ADM-only 消融，目前 **未提供 yaml 文件**——需要自己复制 c7 并关掉对应开关。

### 3.2 改一个参数最少改几行

切换 backbone 从 Sonnet 到 GPT-5:

```yaml
# configs/c7_gpt5.yaml (基于 c7_full.yaml 复制)
models:
  planner:   gpt-5            # 改这一行
  generator: gpt-5            # 改这一行
  # 其余保持 deepseek-v3-2
```

切换 α 调 SGT 激进度:
```yaml
sgt:
  alpha: 1.0      # 1.5 → 1.0 阈值收窄，更易满足 R2 saturation/R3 failure
```

切换关掉 ADM 做消融:
```yaml
adm:
  enabled: false
  enable_links: false
```

### 3.3 跑一个实验的标准命令

```bash
# 1. 选 / 准备 config
cp configs/c7_full.yaml configs/my_locomo_run.yaml
# 编辑模型、l_max、数据路径

# 2. 跑实验 (例: LoCoMo)
python -m costrag.experiments.replay_locomo \
    --config configs/my_locomo_run.yaml \
    --backbone claude-sonnet-4-6 \
    --out runs/my_locomo_run/

# 3. 分析 token log
costrag analyze \
    --log runs/my_locomo_run/usage.jsonl \
    --by stage           # 也可以 --by mechanism / --by all

# 4. 用 prereg 验证 5 条预测
python -m costrag.experiments.prereg \
    --results runs/my_locomo_run/results.json
```

### 3.4 三类关键产物 (每个 run 应有)

```
runs/<experiment_id>/
├── usage.jsonl           # 每次 LLM call 一行；决定一切 $ 报表
├── trajectories.jsonl    # 每个 query 的控制器轨迹；用于 R-rule 直方图
└── results.json          # F1/EM/ROUGE 等 quality 指标，prereg 输入
```

### 3.5 把已跑过的实验**重新定价**

价格表升级后无需重跑实验:

```python
# 把价格更新到 backends/pricing.py
# 然后重读历史 usage.jsonl
from costrag.instrumentation.attributor import load, summary
records = load("runs/old_run/usage.jsonl")
print(summary(records, resolved={"q1": True, ...}))
```

这是 CostRAG instrumentation 解耦设计的直接红利。

---

## 4. 最佳实践

### 4.1 写实验的纪律 (来自我们踩过的坑)

#### 必做
1. **stage_tag 包住每一处 LLM call**: 否则该 call 在 attributor 里归到 `"untagged"`，没法做 stage 归因。
   ```python
   with stage_tag("metadata"):
       llm.call(...)        # ✅
   ```

2. **`query_context(qid)` 包住整个 query 生命周期**: 包括 retrieval bootstrap，否则该 query 的 cost 算不进对应 query id。

3. **mechanism_tags 标注**：任何被 SGT 跳过 / 由 ADM 延迟的 call，调用时打 tag:
   ```python
   llm.call(prompt, _mechanism_tags=["SGT_fall_through_R5"])
   llm.call(prompt, _mechanism_tags=["ADM_link_judge_lazy"])
   ```
   这样 `attributor.by_mechanism` 直接给出"如果没有该机制，会发生多少美元的多余调用"。

4. **`seed` 固定 + log 所有随机决策**: CostRAG 控制器的 planner fall-through、ADM 触发都是非确定的，必须可复现。

5. **跑 ablation 不要忘了 cold-warm 分层**: ADM 暖 cache 后才稳定，前 N 个 query 必须单独报告，否则数字看起来比真实差。

#### 不要做
1. ❌ **绕过 `LLMClient.call()` 直接走 API**: 一次绕过，整张表错位。
2. ❌ **把 `cost_of_call` 拷一份本地缓存**: 真实价格变动时你会忘记更新。
3. ❌ **把 `prereg.py` 的预测改成 post-hoc 报告**: 这就丢了方法论上最大的卖点。

### 4.2 选 stage→model 分配的决策树

```
                          ┌─────────────────────────────────┐
                          │  你最关心什么?                   │
                          └───────────┬─────────────────────┘
                                      │
                    ┌─────────────────┼─────────────────────┐
                    ▼                 ▼                     ▼
              质量优先               $-成本优先         token-成本优先
                    │                 │                     │
                    ▼                 ▼                     ▼
   ┌────────────────────────┐  ┌────────────────────┐  ┌──────────────────┐
   │ planner / generator    │  │ planner / generator│  │ 全部 stage 用    │
   │   → frontier_reasoning │  │   → balanced       │  │ open_hosted /    │
   │ 其余                   │  │ summary/metadata/  │  │ free 档          │
   │   → balanced           │  │ link_judge → budget│  │ 期望小幅折损     │
   └────────────────────────┘  └────────────────────┘  └──────────────────┘
```

CostRAG 默认是中间路径 (paper headline 配置)。FrugalGPT 风格的"先便宜后升级"是单 stage 内部动作，与跨 stage 静态分配正交，你可以叠加。

### 4.3 阈值 α 怎么调?

| α | 行为 | 何时用 |
|---|---|---|
| 0.5 | 阈值窄、R2/R3 极易触发 | 想极致砍 planner 调用，可接受 ABSTAIN 增多 |
| **1.5 (默认)** | 平衡 | 论文与生产 |
| 2.5 | 阈值宽、R5 兜底比例上升 | 质量优先，几乎不让 SGT 决策 |

诊断: `costrag analyze --by mechanism` 看 `SGT_fall_through_R5` 占总 planner 调用的比例。健康值 30%–60%。低于 20% → α 太宽；高于 80% → α 太窄或 query 难度高于标定 C_0。

### 4.4 `k_topk` 与 `weakest_agreement_threshold` 怎么调?

- `k_topk` 应该跟 `index.retrieve_k` 对齐。若你把 retrieve_k 从 10 调到 20，记得也调 SGT。
- `weakest_agreement_threshold = 0.8` 是经验默认 (top-10 中至少 8 个 share 同一 bottleneck 通道)。若你的领域 query 类型同质 (e.g. 全是事实问答)，可以放到 0.7；若你跨多种 query 类型，0.85+ 更保守。

### 4.5 ADM 的 informativeness gating 要不要开?

DESIGN §4.7 把它标为 optional。但 F3 预测的 ≥60% 写侧 token 减若不开启则**达不到**。建议:

- **paper headline 配置**: 默认开启 (修正 F3 一致性)。
- **生产部署**: 看 query 量。query > 1000/天，可保守不开 (避免 metadata 漏抽)；< 100/天，强烈建议开 (写侧成本集中)。

### 4.6 跨 backbone 跑实验的最佳顺序

```
1. 在 sonnet-4-6 上把所有 ablation 跑通 → 这是 SGT 设计阈值的 C_0 分布参考点
2. 切到 gpt-4o-mini → 对比 SGT 触发率 (F5 预测)
3. 切到 deepseek-v3-2 → 对比同价位 budget 模型表现
4. 切到 gpt-5 (frontier) → 上限参考
```

每切一次 backbone 必须重跑 `costrag analyze --by mechanism`，因为 SGT/ADM 的相对节省是 backbone-specific 的。

---

## 5. 排错与常见陷阱

### 5.1 实验数字看起来不对

| 症状 | 检查清单 |
|---|---|
| `$/query` 明显偏低 | 确认 PRICING 表里 model id 拼写 (typo 会 fallback 到 0 价) |
| token 数对得上但 $ 不对 | 确认 attributor 用的是当前 PRICING (你可能改了表但忘了重跑 analyze) |
| SGT 几乎不触发 | 检查 α、检查 `has_evidence` 是否在 R1 后被正确翻转、检查 C_0 是否非空 |
| ADM 触发次数比预期多 | 检查 `enable_links` / `enable_questions`，旧版双触发器可能同时点燃 |
| F1 显著下降 | 看 trajectory 里 ABSTAIN 占比；若 R3_failure_abstain 很多，多半是 R3 阈值过宽，调大 α |

### 5.2 复现旧 paper 数字的注意事项

旧 paper (`main.tex` v1) 的实验环境:
- backbone: MiMo-V2-Pro / DeepSeek-V3.2 / gpt-4o-mini
- embedder: `text-embedding-ada-002`
- LoCoMo: `locomo10` 子集 + 150 平衡 QA
- `retrieve_k=10`, `L_max=3`, link-evolution rebuild `T=100`

CostRAG v0.2 默认改为 `text-embedding-3-small`。**复现旧数字时必须切回 ada-002**，否则 embedding 维度变化会引入混杂。

### 5.3 cost-log 完整性自检

```bash
# 每个 query 至少有 1 个 generator / 1 个 retrieval_bootstrap stage tag
jq -r '.stage' runs/.../usage.jsonl | sort | uniq -c

# 每个 mechanism tag 都该有非零 calls
costrag analyze --log runs/.../usage.jsonl --by mechanism
```

### 5.4 跑前 checklist (论文 / 报告级)

```
[ ] config 文件 commit 到 git，seed=42
[ ] 准备好 resolved.json 旁车文件 (key=query_id, value=bool)
[ ] PRICING 表与本次实验跑的 backbone 一一对应
[ ] 检查 GPU / API quota，至少能 ≥1.5× 预期开销
[ ] dry-run: --n-queries 5 跑一遍，确认 trajectory log 完整
[ ] 全量 run 后，用 prereg.verify(results) 输出 F1–F5 pass/fail
[ ] backup usage.jsonl 到不同存储 (一次实验 = 一次 ground truth)
```

---

## 6. 部署到生产的最小可行路径

### 6.1 当 library 用

```python
from costrag.controller.loop import CostRAGController     # 待实现
from costrag.index.memory import MemoryStore           # 待实现
from costrag.backends.openai_client import OpenAIClient # 待实现
from costrag.instrumentation import TokenLog, query_context

log = TokenLog("/var/log/myapp/usage.jsonl")
llm = OpenAIClient(model="gpt-5", token_log=log)
store = MemoryStore(...)
ctrl = CostRAGController(llm=llm, store=store, l_max=3, sgt_alpha=1.5)

with query_context(req.id):
    answer = ctrl.answer(query=req.query)
```

> **当前阻塞**: `CostRAGController`、`MemoryStore`、真实 client 全部未实现。生产接入需先解决 ARCHITECTURE.md §7 的 P0 缺口。临时方案：用你既有 RAG 栈，**仅引入 instrumentation 子包**，先把 cost 度量协议落地。

### 6.2 当 sidecar (推荐增量接入)

最小价值切口: 即使你不改控制器，仅把 `instrumentation` 装上，立刻获得:

1. `usage.jsonl` 全 stage 日志 → 你能回答"我们花了多少美元在 planner 上？"
2. `$/resolved query` 头条指标 → 工业团队的真实 KPI
3. Re-pricing 能力 → 切换 model 前先离线模拟

```python
# 仅 5 行接入
from costrag.instrumentation import TokenLog, stage_tag, query_context, CallRecord
log = TokenLog("/var/log/myapp/usage.jsonl")

# 你既有代码每个 LLM 调用处:
with query_context(req_id):
    with stage_tag("planner"):
        resp = my_existing_llm.call(prompt)
    log.append(CallRecord(
        timestamp=time.time(), query_id=req_id, stage="planner",
        model="gpt-5", tier="frontier_balanced",
        tokens_in=resp.usage.prompt_tokens,
        tokens_out=resp.usage.completion_tokens,
        latency_ms=...,
    ))
```

### 6.3 数据保留与审计

`usage.jsonl` 是审计级 artifact，建议:

- 按天滚动: `/var/log/costrag/usage-YYYY-MM-DD.jsonl`
- 离线归档到对象存储 (S3 / OSS)，retention ≥ 90 天
- 不要把它当指标系统 (Prometheus) 用，它是事件级日志，不是预聚合

---

## 7. 进阶: 把 CostRAG 协议扩展到你自己的 RAG 栈

### 7.1 把 SGT 从 CostRAG 抽出来用在别处

`ScoreGate` 是纯函数，没有任何 CostRAG 内部依赖。你完全可以在自己的 RAG 系统里:

```python
from costrag.core.gate import ScoreGate, GateHistory
from costrag.core.types import ChannelScore, Action

gate = ScoreGate(alpha=1.5, k_topk=10)
c0_scores = [ChannelScore(s_sem=..., s_kw=...) for cand in your_candidates]
thresholds = gate.calibrate(c0_scores)

history = GateHistory()
for t in range(L_max):
    decision = gate.decide(c_t_scores, history, thresholds)
    if decision.decisive:
        action = decision.action
    else:
        action = your_existing_planner.choose(...)
    # ...
```

唯一前提: 你的检索系统能在二阶段输出每个 candidate 的双通道分数 (语义 + 关键词)。

### 7.2 在你的写路径里 retrofit ADM

把任何"O(N) 写侧 LLM 调用"按以下三步改造:

1. 写入时**只**保存廉价代理: embedding + keywords + cosine candidates。
2. 节点状态加 `LIGHTWEIGHT`/`MATERIALIZED` 二态。
3. 在读路径上首次 `READ_DEPTH` 选中该节点时调用昂贵 judge，写回结果并翻转状态。

ADM 的代码 footprint 很小 (idea-summary §三 估算 ~50 行 Python)，但收益高 (写侧 LLM 调用减 ~70%)。

### 7.3 自定义 mechanism tag 做归因

```python
# 任何你想归因的 call:
llm.call(prompt, _mechanism_tags=["my_new_optimization_v2"])
```

然后 `costrag analyze --by mechanism` 直接出表。这套协议**等于把你自己的 ad-hoc 优化的 ROI 都暴露出来**，是 reviewing 与团队对齐时最便宜的工具。

---

## 8. FAQ

**Q: CostRAG 与 GraphRAG / LazyGraphRAG / Mem0 是替代关系吗?**
A: 不完全是。CostRAG 与它们攻击的是**不同方向**:
- GraphRAG/Mem0 优化的是"知识组织结构"。
- LazyGraphRAG 优化的是"延迟 LLM"。
- CostRAG 优化的是"**度量协议 + free-signal gating**"。
三者**可叠加**：在 GraphRAG/Mem0 的栈上接入 CostRAG instrumentation + SGT，理论上是叠加增益。

**Q: 为什么你们砍掉了 answerability 通道?**
A: EACL 2024 (Weller et al.) 系统性实验显示 expansion 对**强 retriever 有害**。CostRAG 用现代 backbone + 强 embedder 属于强 setup。E1 的目标就是用数据兑现这个理论预测；若结果与理论一致，砍掉该通道为论文减负 30%。

**Q: SGT 与 CRAG 看起来很像，怎么区分?**
A: CRAG 训练一个评估器对检索置信度打分；CostRAG 论证**这个评估器不需要训练**——min-fusion 分数分布本身就是评估器，per-query 标定让它无需跨语料调参。这是核心差异。

**Q: 我能在没有 GPU 的笔记本上跑 CostRAG 吗?**
A: 可以。整个 controller / SGT / ADM 都是纯 CPU 逻辑；唯一耗 GPU 的部分是 embedder (默认用 OpenAI API，不耗本地 GPU)。LLM 调用全部走 API。

**Q: 实验跑了一半挂了，能恢复吗?**
A: 可以。`TokenLog.append()` 每条记录 flush，挂掉前的部分仍可分析。Trajectory 也是 append-only。重启时跳过已完成的 query_id 即可。

**Q: 我能用 vLLM / TGI 本地模型吗?**
A: 可以。继承 `LLMClient` 写一个 `VLLMClient`，覆盖 `_raw_call()` 即可。注意把模型加进 `PRICING` 表 (本地推理可设 `{"in": 0, "out": 0}`，但建议算上摊销硬件成本)。

---

## 9. 一图流总结

```
┌─────────────────────────────────────────────────────────────────────────┐
│                       CostRAG 用户旅程                                  │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  Day 1   读 README + 本 Playbook §1 → 理解为什么不用既有方案             │
│            ↓                                                            │
│  Day 1   pip install -e . → pytest test_e2e_smoke.py 跑通 plumbing      │
│            ↓                                                            │
│  Day 2   选 config (c7_full) + 改 backbone → 跑 mock 实验确认 JSONL     │
│            ↓                                                            │
│  Day 3   真实 backbone + 真实 dataset → 首个 $/resolved 数字            │
│            ↓                                                            │
│  Week 1  反复调 α 与 model 分配 → SGT 触发率落在 30–60%                  │
│            ↓                                                            │
│  Week 2  ADM warm-up curve 落到稳定 → 跑全套 ablation (C0–C7)           │
│            ↓                                                            │
│  Week 3  prereg.verify(results) → 把 F1–F5 写进论文 §5                   │
│            ↓                                                            │
│  Prod    把 instrumentation 接到生产 RAG → cost-aware SLA               │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

如果你只读得动一节，请读 §1.1 和 §4.1。
如果你只跑得起一个命令，请跑 `pytest tests/test_e2e_smoke.py -v`。
如果你只接入一个子包，请接 `costrag.instrumentation`。
