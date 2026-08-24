"""LLM/embedder adapters and the 2026 pricing table.

Every CostRAG component that invokes an LLM does so through an
``LLMClient`` subclass. The base class enforces two invariants:

1. Every call writes a ``CallRecord`` to the active ``TokenLog``.
2. Every call is wrapped by an active stage tag (or "untagged" if not).

This module also exposes the static pricing table used to convert token
counts to dollars (``backends.pricing``).
"""

from costrag.backends.base import LLMClient
from costrag.backends.pricing import PRICING, cost_of
from costrag.backends.tier import ModelTier

__all__ = ["LLMClient", "PRICING", "cost_of", "ModelTier"]
