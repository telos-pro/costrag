"""Bootstrap confidence intervals for the experiment reports.

DESIGN.md §7.7 commits to bootstrap CIs (1000 resamples) on the headline
metric and on the (ours - best baseline) difference. These are what make
the "ours wins" claim defensible rather than a single point estimate.

All functions are pure and deterministic given ``seed``.
"""

from __future__ import annotations

import random
import statistics
from typing import Sequence

DEFAULT_RESAMPLES = 1000
DEFAULT_CI = 0.95


def _percentile(sorted_vals: list[float], q: float) -> float:
    """Linear-interpolated percentile of an already-sorted list."""
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = q * (len(sorted_vals) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return sorted_vals[lo] * (1 - frac) + sorted_vals[hi] * frac


def bootstrap_ci(
    values: Sequence[float],
    *,
    n_resamples: int = DEFAULT_RESAMPLES,
    ci: float = DEFAULT_CI,
    seed: int = 0,
) -> tuple[float, float]:
    """Bootstrap CI for the mean of ``values`` (e.g. per-item 0/1 correctness).

    Returns ``(lo, hi)``. Returns ``(mean, mean)`` for n < 2.
    """
    vals = [float(v) for v in values]
    if len(vals) < 2:
        m = vals[0] if vals else 0.0
        return m, m
    rng = random.Random(seed)
    n = len(vals)
    means: list[float] = []
    for _ in range(n_resamples):
        sample = [vals[rng.randrange(n)] for _ in range(n)]
        means.append(statistics.fmean(sample))
    means.sort()
    tail = (1.0 - ci) / 2.0
    return _percentile(means, tail), _percentile(means, 1.0 - tail)


def bootstrap_diff_ci(
    values_a: Sequence[float],
    values_b: Sequence[float],
    *,
    n_resamples: int = DEFAULT_RESAMPLES,
    ci: float = DEFAULT_CI,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Paired bootstrap CI for ``mean(a) - mean(b)``.

    ``values_a`` and ``values_b`` must be aligned item-by-item (same
    questions, same order). Returns ``(diff, lo, hi)``; a CI excluding 0
    means the difference is significant at the ``ci`` level.
    """
    a = [float(v) for v in values_a]
    b = [float(v) for v in values_b]
    if len(a) != len(b):
        raise ValueError(f"unaligned paired inputs: {len(a)} vs {len(b)}")
    point = (statistics.fmean(a) - statistics.fmean(b)) if a else 0.0
    if len(a) < 2:
        return point, point, point
    rng = random.Random(seed)
    n = len(a)
    diffs: list[float] = []
    for _ in range(n_resamples):
        idx = [rng.randrange(n) for _ in range(n)]
        ma = statistics.fmean([a[i] for i in idx])
        mb = statistics.fmean([b[i] for i in idx])
        diffs.append(ma - mb)
    diffs.sort()
    tail = (1.0 - ci) / 2.0
    return point, _percentile(diffs, tail), _percentile(diffs, 1.0 - tail)


def fmt_ci(lo: float, hi: float) -> str:
    """Render a CI as a compact ``[lo, hi]`` cell."""
    return f"[{lo:.4f}, {hi:.4f}]"


def cohens_kappa(labels_a: Sequence, labels_b: Sequence) -> float:
    """Cohen's κ — chance-corrected agreement of two aligned label sequences.

    ``κ = (po - pe) / (1 - pe)`` where ``po`` is the observed agreement rate
    and ``pe`` is the agreement expected if the two raters labelled
    independently at their observed marginal rates. Used for the judge
    sensitivity analysis (agreement between the primary and a secondary LLM
    judge). Labels may be any hashable value (bool / int / str).

    Returns 1.0 when the two raters agree on every item with no label
    variance (``pe == 1``), and 0.0 for an empty input.
    """
    a = list(labels_a)
    b = list(labels_b)
    if len(a) != len(b):
        raise ValueError(f"unaligned inputs: {len(a)} vs {len(b)}")
    n = len(a)
    if n == 0:
        return 0.0
    po = sum(1 for x, y in zip(a, b) if x == y) / n
    labels = set(a) | set(b)
    pe = sum(
        (sum(1 for x in a if x == lbl) / n) * (sum(1 for y in b if y == lbl) / n)
        for lbl in labels
    )
    if pe >= 1.0:
        return 1.0 if po >= 1.0 else 0.0
    return (po - pe) / (1.0 - pe)


def kappa_label(kappa: float) -> str:
    """Landis & Koch (1977) verbal label for a Cohen's κ value."""
    if kappa < 0.0:
        return "poor"
    if kappa <= 0.20:
        return "slight"
    if kappa <= 0.40:
        return "fair"
    if kappa <= 0.60:
        return "moderate"
    if kappa <= 0.80:
        return "substantial"
    return "almost perfect"
