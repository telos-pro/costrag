| Timestamp | Backbone | Method | Model | Judge Acc | Judge Acc 95%CI | Overall F1 | $/Query | LLM Latency/Q (s) | Multi-Hop ROUGE-L | Temporal ROUGE-L | Open-Domain ROUGE-L | Adversarial ROUGE-L |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| latest-deepseek-v4-flash | deepseek-v4-flash | naive-rag | deepseek-v4-flash | 0.2920 | [0.2719, 0.3127] | 0.2406 | $0.0001 | 1.34 | 0.1751 | 0.2021 | 0.0802 | 0.1033 |
| latest-deepseek-v4-flash | deepseek-v4-flash | hybrid-rag | deepseek-v4-flash | 0.3666 | [0.3459, 0.3882] | 0.3012 | $0.0001 | 0.74 | 0.1803 | 0.2753 | 0.0792 | 0.1298 |
| latest-deepseek-v4-flash | deepseek-v4-flash | amem | deepseek-v4-flash | 0.3308 | [0.3112, 0.3535] | 0.2521 | $0.0015 | 21.15 | 0.1831 | 0.1591 | 0.0921 | 0.2022 |
| latest-deepseek-v4-flash | deepseek-v4-flash | memgpt | deepseek-v4-flash | 0.3092 | [0.2890, 0.3308] | 0.2520 | $0.0002 | 3.99 | 0.1877 | 0.2319 | 0.0906 | 0.1043 |
| latest-deepseek-v4-flash | deepseek-v4-flash | memorybank | deepseek-v4-flash | 0.3369 | [0.3162, 0.3590] | 0.2580 | $0.0002 | 1.73 | 0.2056 | 0.2068 | 0.0617 | 0.1520 |
| latest-deepseek-v4-flash | deepseek-v4-flash | **CostRAG** | deepseek-v4-flash | 0.4033 | [0.3792, 0.4245] | 0.3171 | $0.0008 | 17.71 | 0.2033 | 0.2253 | 0.1041 | 0.1707 |
| latest-deepseek-v4-pro | deepseek-v4-pro | naive-rag | deepseek-v4-pro | 0.3011 | [0.2800, 0.3228] | 0.2816 | $0.0011 | 1.51 | 0.2303 | 0.2609 | 0.1269 | 0.0786 |
| latest-deepseek-v4-pro | deepseek-v4-pro | hybrid-rag | deepseek-v4-pro | 0.3721 | [0.3520, 0.3918] | 0.3480 | $0.0011 | 1.53 | 0.2456 | 0.3328 | 0.1024 | 0.1079 |
| latest-deepseek-v4-pro | deepseek-v4-pro | amem | deepseek-v4-pro | 0.3307 | [0.3112, 0.3525] | 0.3021 | $0.0230 | 92.35 | 0.2552 | 0.2697 | 0.0892 | 0.0993 |
| latest-deepseek-v4-pro | deepseek-v4-pro | memgpt | deepseek-v4-pro | 0.3314 | [0.3091, 0.3537] | 0.3048 | $0.0031 | 5.27 | 0.2308 | 0.2892 | 0.1059 | 0.1155 |
| latest-deepseek-v4-pro | deepseek-v4-pro | memorybank | deepseek-v4-pro | 0.3608 | [0.3384, 0.3827] | 0.3178 | $0.0024 | 2.68 | 0.2815 | 0.2649 | 0.1372 | 0.1001 |
| latest-deepseek-v4-pro | deepseek-v4-pro | **CostRAG** | deepseek-v4-pro | 0.4139 | [0.3917, 0.4361] | 0.3737 | $0.0089 | 22.48 | 0.2844 | 0.3323 | 0.1337 | 0.0977 |
| latest-gpt-4o-mini | gpt-4o-mini | naive-rag | gpt-4o-mini | 0.3248 | [0.3056, 0.3464] | 0.3057 | $0.0001 | 1.84 | 0.2117 | 0.2651 | 0.1144 | 0.1907 |
| latest-gpt-4o-mini | gpt-4o-mini | hybrid-rag | gpt-4o-mini | 0.4129 | [0.3922, 0.4336] | 0.3771 | $0.0001 | 3.90 | 0.2229 | 0.3301 | 0.1041 | 0.2618 |
| latest-gpt-4o-mini | gpt-4o-mini | amem | gpt-4o-mini | 0.3147 | [0.2945, 0.3353] | 0.2923 | $0.0023 | 41.20 | 0.1957 | 0.2562 | 0.0779 | 0.2260 |
| latest-gpt-4o-mini | gpt-4o-mini | memgpt | gpt-4o-mini | 0.3248 | [0.3046, 0.3474] | 0.3102 | $0.0003 | 5.96 | 0.2110 | 0.2851 | 0.1155 | 0.1954 |
| latest-gpt-4o-mini | gpt-4o-mini | memorybank | gpt-4o-mini | 0.3776 | [0.3560, 0.3993] | 0.3380 | $0.0002 | 1.78 | 0.2649 | 0.2851 | 0.0732 | 0.2502 |
| latest-gpt-4o-mini | gpt-4o-mini | **CostRAG** | gpt-4o-mini | 0.4401 | [0.4199, 0.4607] | 0.4072 | $0.0010 | 13.62 | 0.2699 | 0.3668 | 0.1468 | 0.2992 |
