"""Channel score fusion.

This module implements the score combination rules. The default in CostRAG
is the **weakest-link min-fusion**: a candidate is admitted only when all
admissible channels agree it is non-trivially supported.

Why min-fusion (conjunction) rather than weighted sum (disjunction)?
-------------------------------------------------------------------
Weighted-sum fusion allows a single dominant channel to mask a weak one
(e.g., a candidate with strong semantic similarity but no terminological
overlap can be ranked high). In long-document and long-conversation QA,
where evidence must satisfy *multiple* properties simultaneously, the
conjunctive admission criterion empirically outperforms additive fusion.

This is also the theoretical reason QuALITY-style multiple-choice items
*regress* under min-fusion: when answer evidence is a single decisive
span, disjunctive admission (weighted sum) is correct.

Public functions
----------------
* ``min_fusion(score)`` — primary fusion rule
* ``softmin_fusion(score, tau)`` — optional Pareto-knob variant (future work)
* ``normalize_per_query(scores)`` — per-query min-max normalization to
  make scores from different channels comparable
"""

from __future__ import annotations

import math
from typing import Sequence

from costrag.core.types import ChannelScore


# ---------------------------------------------------------------------------
# Min-fusion (default rule, equation 1 of the paper)
# ---------------------------------------------------------------------------


def min_fusion(score: ChannelScore) -> float:
    """Conjunctive min-fusion over admissible channels.

    Parameters
    ----------
    score : ChannelScore
        Per-candidate channel scores.

    Returns
    -------
    float
        The minimum across present channels. A proxied answerability
        score (``score.is_proxy=True``) is excluded — the candidate
        gracefully degrades to 2-channel fusion.

    Notes
    -----
    For candidates with proxied answerability, this is equivalent to
    ``min(s_sem, s_kw)``, deliberately bypassing the unreliable proxy
    rather than letting it contaminate the ranking.
    """
    chans = score.channels_present()
    if not chans:
        raise ValueError("ChannelScore has no admissible channels")
    return min(chans)


# ---------------------------------------------------------------------------
# Softmin (budget-aware variant; reserved for future work)
# ---------------------------------------------------------------------------


def softmin_fusion(score: ChannelScore, tau: float = 0.0) -> float:
    """Temperature-parameterized softmin between min and mean.

    Parameters
    ----------
    score : ChannelScore
    tau   : float, default 0.0
        ``tau=0`` recovers strict min-fusion (conjunction). As ``tau→∞``,
        the result approaches the arithmetic mean (disjunction).

    Returns
    -------
    float
        Softmin score.

    Notes
    -----
    This function is provided to anticipate Future Work item #2 in
    DESIGN.md (budget-aware fusion knob). The paper's main experiments
    use ``min_fusion`` (equivalent to tau=0).

    For numerical stability we use the log-sum-exp trick on negated
    values; mathematically equivalent to::

        softmin(x; tau) = -tau * log(sum_i exp(-x_i / tau)) + tau*log(n)

    when tau > 0, and ``min(x)`` when tau == 0.
    """
    chans = score.channels_present()
    if not chans:
        raise ValueError("ChannelScore has no admissible channels")
    if tau == 0.0:
        return min(chans)
    # log-sum-exp on negated values, then negate
    neg = [-c / tau for c in chans]
    m = max(neg)
    lse = m + math.log(sum(math.exp(n - m) for n in neg))
    # Subtract log(n) to recover the conventional "mean-when-tau-large"
    # behaviour rather than "sum-when-tau-large".
    return -(tau * (lse - math.log(len(chans))))


# ---------------------------------------------------------------------------
# Per-query normalization
# ---------------------------------------------------------------------------


def normalize_per_query(scores: Sequence[ChannelScore]) -> list[ChannelScore]:
    """Min-max normalize each channel across the candidate pool.

    The original Hybrid RAPTOR paper applies per-query min-max
    normalization so that channel scores live in comparable [0, 1]
    ranges before fusion. We replicate that here.

    Edge case: when all candidates have the same value on a channel,
    the normalized score is 0.5 (centered).

    Parameters
    ----------
    scores : sequence of ChannelScore

    Returns
    -------
    list[ChannelScore]
        New list with normalized fields. Input is not mutated.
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

    has_real_ans = any(s.s_ans is not None and not s.is_proxy for s in scores)
    if has_real_ans:
        # Normalize only over the real (non-proxy) values; proxies remain
        # proxies.
        real_vals = [s.s_ans for s in scores if s.s_ans is not None and not s.is_proxy]
        lo, hi = min(real_vals), max(real_vals)
        ans = []
        for s in scores:
            if s.s_ans is None or s.is_proxy:
                ans.append(s.s_ans)
            else:
                ans.append((s.s_ans - lo) / (hi - lo) if hi - lo > 1e-12 else 0.5)
    else:
        ans = [s.s_ans for s in scores]

    return [
        ChannelScore(
            s_sem=sem[i],
            s_kw=kw[i],
            s_ans=ans[i],
            is_proxy=scores[i].is_proxy,
        )
        for i in range(len(scores))
    ]


# ---------------------------------------------------------------------------
# Weakest-channel agreement (for SGT rule R2)
# ---------------------------------------------------------------------------


def weakest_channel_agreement(top_k: Sequence[ChannelScore]) -> float:
    """Fraction of top-k candidates whose weakest channel is the same.

    SGT rule R2 (saturation) requires both (a) high min-fusion scores
    and (b) consistency on *which* channel is the bottleneck. The
    intuition: if all top-k agree that the same channel is weakest,
    further reading is unlikely to expose a new bottleneck.

    Returns
    -------
    float in [0, 1]
        The fraction of top-k whose argmin coincides with the modal
        weakest channel.
    """
    if not top_k:
        return 0.0
    weakest_dims: list[str] = []
    for cs in top_k:
        chans: dict[str, float] = {"sem": cs.s_sem, "kw": cs.s_kw}
        if cs.s_ans is not None and not cs.is_proxy:
            chans["ans"] = cs.s_ans
        weakest_dims.append(min(chans, key=chans.get))
    modal = max(set(weakest_dims), key=weakest_dims.count)
    return weakest_dims.count(modal) / len(weakest_dims)
