# Per-category comparison — `CostRAG` vs `hybrid-rag` — run `20260518-090852`

- **Backbone**: `deepseek-v4-flash` (`deepseek-v4-flash`)
- **Metric**: LLM-judge accuracy (primary judge, EVAL.md §5)
- **Paired questions**: 1986 (shared `qa_id`, both judged)

Gap = `acc(A) − acc(B)`, paired bootstrap 95% CI over shared `qa_id`s. A CI excluding 0 means the per-category gap is significant at 95%.

| Category | n | acc CostRAG | acc hybrid-rag | gap (A−B) | 95% CI | verdict |
|---|--:|--:|--:|--:|---|---|
| **Overall** | 1986 | 0.4033 | 0.3666 | +0.0368 | [0.0201, 0.0544] | significant ✓ |
| Multi-Hop | 282 | 0.2482 | 0.1950 | +0.0532 | [0.0035, 0.1028] | significant ✓ |
| Temporal | 321 | 0.2617 | 0.2835 | -0.0218 | [-0.0717, 0.0219] | ns |
| Open-Domain | 96 | 0.1667 | 0.1562 | +0.0104 | [-0.0625, 0.0833] | ns |
| Single-Hop | 841 | 0.6635 | 0.6088 | +0.0547 | [0.0273, 0.0833] | significant ✓ |
| Adversarial | 446 | 0.1637 | 0.1233 | +0.0404 | [0.0090, 0.0717] | significant ✓ |

## Summary

- `CostRAG` **significantly wins**: Multi-Hop, Single-Hop, Adversarial.

