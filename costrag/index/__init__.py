"""Retrieval indices: Hybrid RAPTOR tree + A-MEM-style memory store.

Both index types support the ADM lifecycle (lightweight on construction
and write, materialized on demand). The retriever implements channel
cascade: cheap channels (semantic + keyword) first to produce a
shortlist, expensive channels (answerability) only on the shortlist.

This subpackage is a stub-grade scaffold; concrete implementations are
filled in during Implementation Week 2 (eager versions reproducing
RAPTOR baselines) and Week 5 (ADM-enabled lazy versions).
"""
