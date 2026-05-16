"""Baseline / reference QA methods for the head-to-head comparison.

* ``naive_rag.NaiveRAG`` — flat dense top-k retrieval + single generation.
* ``amem_adapter.AMem``  — the agentic-memory method from ``references/A-mem``.

Both route every LLM call through CostRAG's instrumented ``LLMClient`` so
their absolute token / dollar cost is comparable with "ours".
"""
