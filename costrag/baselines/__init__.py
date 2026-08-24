"""Baseline / reference QA methods for the head-to-head comparison.

* ``rag.DenseRAG``   (``naive-rag``)  — pure dense retrieval + generation.
* ``rag.HybridRAG``  (``hybrid-rag``) — CostRAG two-channel retriever,
  no controller (the controller ablation of "ours").
* ``amem_adapter.AMem`` (``amem``)    — the agentic-memory method from
  ``references/A-mem``.

All route every LLM call through CostRAG's instrumented ``LLMClient`` so
their absolute token / dollar / latency cost is comparable with "ours".
"""
