"""Model pricing tiers.

The tier taxonomy is paper-level (used in §4.2 to define the canonical
stage→tier assignment) AND code-level (used to dispatch capability
checks and default config choices).

A model belongs to exactly one tier. Tier boundaries are coarse — within
a tier, exact pricing varies, but the *order of magnitude* of cost is
preserved. This matches the experimental intent of the paper, where the
exact model within a tier is a sensitivity-axis rather than a primary
variable.
"""

from __future__ import annotations

from enum import Enum


class ModelTier(str, Enum):
    """Five-level taxonomy of 2026 model pricing.

    Notes
    -----
    * ``FRONTIER_REASONING``: O(>$10 / 1M input). Reserved for use cases
      where reasoning quality dominates cost concerns.
    * ``FRONTIER_BALANCED``: O($1–5 / 1M input). The default "good"
      tier — Claude Sonnet, GPT-5, MiMo-V2-Pro.
    * ``BUDGET``: O($0.1–0.5 / 1M input). DeepSeek V3.2, GPT-4o-mini.
    * ``OPEN_HOSTED``: O($0.04–0.5 / 1M input). Llama 4, Mistral via
      Together / Groq / Fireworks.
    * ``FREE``: $0 (rate-limited). DeepSeek R1, Llama 3.3 via
      OpenRouter free tier.
    """

    FRONTIER_REASONING = "frontier_reasoning"
    FRONTIER_BALANCED = "frontier_balanced"
    BUDGET = "budget"
    OPEN_HOSTED = "open_hosted"
    FREE = "free"
