| Timestamp | Backbone | Method | Model | Judge Acc | Judge Acc 95%CI | Overall F1 | $/Query | LLM Latency/Q (s) | Multi-Hop ROUGE-L | Temporal ROUGE-L | Open-Domain ROUGE-L | Adversarial ROUGE-L |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 20260521-125237 | kimi-k2-6 | naive-rag | moonshot-kimi-k2-6 | 0.4000 | [0.0000, 0.8000] | 0.4000 | $0.0018 | 7.75 | 0.5000 | 0.0000 | - | - |
| 20260521-125237 | kimi-k2-6 | hybrid-rag | moonshot-kimi-k2-6 | 0.2000 | [0.0000, 0.6000] | 0.3333 | $0.0020 | 5.73 | 0.4167 | 0.0000 | - | - |
| 20260521-125237 | kimi-k2-6 | amem | moonshot-kimi-k2-6 | 0.4000 | [0.0000, 0.8000] | 0.4000 | $0.0488 | 387.76 | 0.5000 | 0.0000 | - | - |
| 20260521-125237 | kimi-k2-6 | memgpt | moonshot-kimi-k2-6 | 0.4000 | [0.0000, 0.8000] | 0.4667 | $0.0025 | 17.70 | 0.5833 | 0.0000 | - | - |
| 20260521-125237 | kimi-k2-6 | memorybank | moonshot-kimi-k2-6 | 0.4000 | [0.0000, 0.8000] | 0.5333 | $0.0027 | 14.40 | 0.6667 | 0.0000 | - | - |
| 20260521-125237 | kimi-k2-6 | **CostRAG** | moonshot-kimi-k2-6 | 0.6000 | [0.2000, 1.0000] | 0.7000 | $0.0211 | 240.91 | 0.8000 | 0.0000 | - | - |
