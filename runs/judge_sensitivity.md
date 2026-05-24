# Judge Sensitivity Analysis — run `20260518-090852`

- **Primary judge**: `gpt-5` (pre-registered, EVAL.md §5)
- **Secondary judge**: `gpt-4o`
- **Backbone (generator under test)**: `deepseek-v4-flash` (`deepseek-v4-flash`)
- **Scope**: full run
- **Secondary judge LLM calls (cache misses)**: 2106

The secondary verdicts are not written back into the run's result files; they live only in the judge cache and in this report.

## 1. Inter-judge agreement

| Scope | n | Raw agreement | Cohen's κ | κ label |
|---|--:|--:|--:|---|
| **Overall** | 11916 | 0.9165 | 0.8215 | almost perfect |
| Multi-Hop | 1692 | 0.9060 | 0.7422 | substantial |
| Temporal | 1926 | 0.8619 | 0.6755 | substantial |
| Open-Domain | 576 | 0.9497 | 0.8297 | almost perfect |
| Single-Hop | 5046 | 0.9522 | 0.9031 | almost perfect |
| Adversarial | 2676 | 0.8879 | 0.6383 | substantial |

*κ labels (Landis & Koch 1977): ≤0.20 slight · ≤0.40 fair · ≤0.60 moderate · ≤0.80 substantial · >0.80 almost perfect.*

## 2. Per-method judge accuracy under each judge

| Method | Acc (`gpt-5`) | Acc (`gpt-4o`) | Δ (sec − pri) |
|---|--:|--:|--:|
| naive-rag | 0.2920 | 0.3545 | +0.0624 |
| hybrid-rag | 0.3666 | 0.4265 | +0.0599 |
| amem | 0.3308 | 0.3902 | +0.0594 |
| memgpt | 0.3092 | 0.3696 | +0.0604 |
| memorybank | 0.3369 | 0.4008 | +0.0639 |
| **CostRAG** | 0.4033 | 0.4562 | +0.0529 |

## 3. Headline robustness — `ours − best baseline`

| Judge | ours | best baseline | gap | paired 95% CI | n | verdict |
|---|--:|---|--:|---|--:|---|
| `gpt-5` | 0.4033 | hybrid-rag (0.3666) | +0.0368 | [0.0201, 0.0544] | 1986 | significant ✓ |
| `gpt-4o` | 0.4562 | hybrid-rag (0.4265) | +0.0297 | [0.0121, 0.0468] | 1986 | significant ✓ |

**Conclusion:** the headline result — CostRAG beats the best baseline in LLM-judge accuracy — holds with a significant positive gap under **both** judges. The claim is judge-robust.

