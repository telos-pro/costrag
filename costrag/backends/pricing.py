"""2026 LLM pricing table (USD per 1M tokens).

This table is the single source of truth for cost computation throughout
CostRAG. Prices are snapshot values from May 2026 public price lists;
update them as needed for re-pricing experiments.

When experiments require alternative pricing (e.g., re-pricing existing
trajectories under different model assignments), modify or override this
table directly — all post-hoc analysis uses the current ``PRICING`` dict.
"""

from __future__ import annotations

from costrag.backends.tier import ModelTier


PRICING: dict[str, dict] = {
    # ── Frontier reasoning tier ─────────────────────────────────────
    "claude-opus-4-6":     {"in": 5.00,  "out": 25.00, "tier": ModelTier.FRONTIER_REASONING},
    "gpt-5.6-sol":         {"in": 5.00,  "out": 30.00, "tier": ModelTier.FRONTIER_REASONING},
    "gpt-5-pro":           {"in": 15.00, "out": 75.00, "tier": ModelTier.FRONTIER_REASONING},

    # ── Frontier balanced tier ──────────────────────────────────────
    "claude-sonnet-4-6":   {"in": 3.00,  "out": 15.00, "tier": ModelTier.FRONTIER_BALANCED},
    "gpt-5":               {"in": 2.50,  "out": 15.00, "tier": ModelTier.FRONTIER_BALANCED},
    "gpt-4o":              {"in": 2.50,  "out": 10.00, "tier": ModelTier.FRONTIER_BALANCED},
    "gemini-3-1-pro":      {"in": 2.00,  "out": 12.00, "tier": ModelTier.FRONTIER_BALANCED},
    "mimo-v2-pro":         {"in": 0.50,  "out": 1.50,  "tier": ModelTier.FRONTIER_BALANCED},
    # DeepSeek V4 Pro: list price at the time of experiments (May 2026,
    # pre-2026-05-22). Originally framed as a 75%-off promo through
    # 2026-05-31; on 2026-05-22 DeepSeek announced the discount is
    # permanent, so the post-2026-05-22 list rate is in=$0.435,
    # out=$0.87. We retain the pre-cut rate here so all $ figures in
    # the submitted paper are reproducible; re-pricing under the new
    # permanent rate is a uniform x0.25 rescale (within-LLM rankings
    # invariant). For post-cut re-pricing use in=0.435, out=0.87.
    "deepseek-v4-pro":     {"in": 1.74,  "out": 3.48,  "tier": ModelTier.FRONTIER_BALANCED},

    # ── Budget tier ─────────────────────────────────────────────────
    "gpt-5.6-luna":       {"in": 0.20,  "out": 1.20,  "tier": ModelTier.BUDGET},
    "gpt-4o-mini":         {"in": 0.15,  "out": 0.60,  "tier": ModelTier.BUDGET},
    "deepseek-v3-2":       {"in": 0.14,  "out": 0.28,  "tier": ModelTier.BUDGET},
    "deepseek-v4-flash":   {"in": 0.14,  "out": 0.28,  "tier": ModelTier.BUDGET},
    "claude-haiku-4-5":    {"in": 0.25,  "out": 1.25,  "tier": ModelTier.BUDGET},
    "tencent-hy3-preview": {"in": 0.066, "out": 0.26,  "tier": ModelTier.BUDGET},

    # ── Open-source hosted tier ─────────────────────────────────────
    "llama-4-70b-together":{"in": 0.20,  "out": 0.40,  "tier": ModelTier.OPEN_HOSTED},
    "mistral-large-groq":  {"in": 0.30,  "out": 0.60,  "tier": ModelTier.OPEN_HOSTED},
    "llama-4-70b-fireworks":{"in": 0.25, "out": 0.50,  "tier": ModelTier.OPEN_HOSTED},
    "moonshot-kimi-k2-6":  {"in": 0.73,  "out": 3.49,  "tier": ModelTier.OPEN_HOSTED},

    # ── Free tier ───────────────────────────────────────────────────
    "deepseek-r1-free":    {"in": 0.00,  "out": 0.00,  "tier": ModelTier.FREE},
    "llama-3-3-70b-free":  {"in": 0.00,  "out": 0.00,  "tier": ModelTier.FREE},

    # ── Embedding models (only input is billed; ``out`` set to 0) ──
    "openai-text-embedding-3-small": {"in": 0.02, "out": 0.00, "tier": ModelTier.BUDGET},
    "openai-text-embedding-3-large": {"in": 0.13, "out": 0.00, "tier": ModelTier.BUDGET},
    "openai-text-embedding-ada-002": {"in": 0.10, "out": 0.00, "tier": ModelTier.BUDGET},
    "bge-large-self-hosted":         {"in": 0.00, "out": 0.00, "tier": ModelTier.FREE},

    # ── Mock for tests ──────────────────────────────────────────────
    "mock":                {"in": 0.00,  "out": 0.00,  "tier": ModelTier.FREE},
}


def cost_of(model: str, tokens_in: int, tokens_out: int) -> float:
    """Compute the dollar cost of a single call.

    This is the **single source of truth** for the per-call cost formula.
    ``costrag.core.budget.cost_of_call`` is a thin re-export of this
    function, kept for the public name used in cost aggregation; both
    names share this one implementation so they can never drift.

    Raises
    ------
    KeyError
        If ``model`` is not in the price table. Unknown models must be
        registered explicitly — silent fallback would mask measurement
        errors.
    """
    p = PRICING[model]
    return tokens_in / 1_000_000 * p["in"] + tokens_out / 1_000_000 * p["out"]
