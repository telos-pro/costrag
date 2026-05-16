"""Channel score fusion.

CostRAG fuses two channels — semantic and keyword — by **weakest-link
min-fusion**: a candidate is admitted only when *both* channels agree it
is non-trivially supported.

Why min-fusion (conjunction) rather than weighted sum (disjunction)?
-------------------------------------------------------------------
Weighted-sum fusion lets a single dominant channel mask a weak one (e.g.
strong semantic similarity but no terminological overlap). In long-form
QA, where evidence must satisfy multiple properties at once, conjunctive
admission empirically outperforms additive fusion. (It is also why
QuALITY-style single-decisive-span multiple-choice can regress under
min-fusion — see DESIGN §7.3.)

Public functions
----------------
* ``min_fusion(score)`` — primary fusion rule.
* ``softmin_fusion(score, tau)`` — temperature-parameterized variant
  between min (tau=0) and mean (tau→∞); reserved for the budget-aware
  knob (DESIGN Future Work).
* ``normalize_per_query(scores)`` — per-query min-max normalization so
  the two channels are comparable before fusion.
* ``weakest_channel_agreement(top_k)`` — for SGT rule R2.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Sequence

from costrag.core.types import ChannelScore


# ---------------------------------------------------------------------------
# Min-fusion (default rule)
# ---------------------------------------------------------------------------


def min_fusion(score: ChannelScore) -> float:
    """Conjunctive min-fusion: the smaller of the two channels."""
    return min(score.s_sem, score.s_kw)


# ---------------------------------------------------------------------------
# Softmin (budget-aware variant; reserved for future work)
# ---------------------------------------------------------------------------


def softmin_fusion(score: ChannelScore, tau: float = 0.0) -> float:
    """Temperature-parameterized softmin between min and mean.

    Computed as a softmax-weighted average of the channels, where the
    weights favour the *smaller* channel:

        w_i = softmax(-c_i / tau),   result = Σ w_i · c_i

    ``tau → 0+`` puts all weight on the smallest channel, recovering
    strict ``min_fusion`` (conjunction); ``tau → ∞`` makes the weights
    uniform, recovering the arithmetic mean (disjunction). The result is
    therefore always within ``[min(chans), mean(chans)]``.

    Reserved for the budget-aware fusion knob (DESIGN Future Work); the
    paper's main experiments use ``min_fusion`` (equivalent to tau=0).
    """
    chans = [score.s_sem, score.s_kw]
    if tau <= 0.0:
        return min(chans)
    # Softmax over -c/tau (numerically stabilized), then weighted average.
    neg = [-c / tau for c in chans]
    m = max(neg)
    exps = [math.exp(n - m) for n in neg]
    z = sum(exps)
    weights = [e / z for e in exps]
    return sum(w * c for w, c in zip(weights, chans))


# ---------------------------------------------------------------------------
# Per-query normalization
# ---------------------------------------------------------------------------


def normalize_per_query(scores: Sequence[ChannelScore]) -> list[ChannelScore]:
    """Min-max normalize each channel across the candidate pool.

    Per-query min-max normalization puts both channels in comparable
    [0, 1] ranges before fusion. When all candidates share a channel
    value, the normalized score is 0.5 (centered). The input is not
    mutated.
    """
    if not scores:
        return []

    def norm(values: list[float]) -> list[float]:
        lo, hi = min(values), max(values)
        if hi - lo < 1e-12:
            return [0.5] * len(values)
        return [(v - lo) / (hi - lo) for v in values]

    sem = norm([s.s_sem for s in scores])
    kw = norm([s.s_kw for s in scores])
    return [ChannelScore(s_sem=sem[i], s_kw=kw[i]) for i in range(len(scores))]


# ---------------------------------------------------------------------------
# Weakest-channel agreement (for SGT rule R2)
# ---------------------------------------------------------------------------


def weakest_channel_agreement(top_k: Sequence[ChannelScore]) -> float:
    """Fraction of top-k whose binding (lower) channel is the same.

    SGT rule R2 (saturation) requires both (a) high min-fusion scores and
    (b) consistency on *which* channel is the bottleneck. If all top-k
    agree the same channel is binding, further reading is unlikely to
    expose a new bottleneck.

    Returns
    -------
    float in [0, 1]
        Fraction of top-k whose binding channel coincides with the modal
        binding channel.
    """
    if not top_k:
        return 0.0
    binding = ["sem" if cs.s_sem <= cs.s_kw else "kw" for cs in top_k]
    modal, modal_count = Counter(binding).most_common(1)[0]
    return modal_count / len(binding)
