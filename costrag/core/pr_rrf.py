"""
PR-RRF: Peak-Ratio Reciprocal Rank Fusion.

Adaptive fusion of multiple retrievers (e.g., BM25 + dense embedding) where each
retriever's vote weight is set by the peakedness of its own top-K score
distribution. Zero training, scale-free, no softmax/entropy/temperature.

    Per-retriever peak ratio:   kappa_r = 1 - s_r_K / s_r_1
    Normalized weight:          w_r     = kappa_r / sum_r kappa_r
    Fusion:                     score(d) = sum_r w_r / (k0 + rank_r(d))

Degenerate cases:
    - All retrievers flat (s_1 == s_K)  -> uniform weights, i.e. plain RRF.
    - One retriever flat, another peaked -> hard-routes to the peaked one.
    - Equal peakedness                  -> equivalent to plain RRF.
"""

from collections import defaultdict
from typing import Hashable, List, Sequence, Tuple

Ranking = Sequence[Tuple[Hashable, float]]  # sorted descending by score


def peak_ratio(scores: Sequence[float]) -> float:
    """Per-retriever confidence kappa = 1 - s_K / s_1, clipped to [0, 1].

    Scale-free: directly comparable across retrievers with different score
    scales (BM25 magnitudes vs. cosine similarities).
    """
    if not scores:
        return 0.0
    s1, sK = scores[0], scores[-1]
    if s1 <= 0:
        # No positive signal -- treat as no confidence.
        return 0.0
    return max(0.0, min(1.0, 1.0 - sK / s1))


def pr_rrf(
    rankings: Sequence[Ranking],
    K: int = 100,
    k0: int = 60,
) -> List[Tuple[Hashable, float]]:
    """Fuse N ranked lists via Peak-Ratio weighted Reciprocal Rank Fusion.

    Args:
        rankings: each ranking is a list of (doc_id, score), sorted descending.
                  Score scales across retrievers need not be commensurate.
        K:  top-K truncation, used both for the fusion pool and for the
            peak-ratio confidence estimate.
        k0: RRF smoothing constant (60 is the standard default).

    Returns:
        Fused ranking [(doc_id, fused_score), ...] sorted descending.
    """
    truncated = [list(r[:K]) for r in rankings]
    kappas = [peak_ratio([s for _, s in r]) for r in truncated]

    total = sum(kappas)
    if total == 0:
        # All retrievers flat -> degrade to uniform-weight RRF.
        weights = [1.0 / len(rankings)] * len(rankings)
    else:
        weights = [k / total for k in kappas]

    fused: defaultdict = defaultdict(float)
    for w, r in zip(weights, truncated):
        for rank, (doc, _) in enumerate(r, start=1):
            fused[doc] += w / (k0 + rank)

    return sorted(fused.items(), key=lambda x: x[1], reverse=True)


# ---------------------------------------------------------------------------
# Smoke test / illustration
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # Toy scenario: BM25 is sharply peaked on d1 (top-1 = 25, tail ~ 7).
    #               Dense retriever is flat (top-1 = 0.81, tail = 0.77).
    # We expect PR-RRF to lean toward BM25's verdict (d1).
    bm25  = [("d1", 25.0), ("d2", 8.0),  ("d3", 7.5),  ("d4", 7.0),  ("d5", 6.8)]
    dense = [("d3", 0.81), ("d6", 0.80), ("d1", 0.79), ("d7", 0.78), ("d8", 0.77)]

    kB = peak_ratio([s for _, s in bm25])
    kE = peak_ratio([s for _, s in dense])
    print(f"kappa(BM25)  = {kB:.4f}")
    print(f"kappa(Dense) = {kE:.4f}")
    print(f"weights      = (BM25={kB / (kB + kE):.3f}, Dense={kE / (kB + kE):.3f})")
    print()
    print("Fused ranking (PR-RRF):")
    for doc, s in pr_rrf([bm25, dense], K=5):
        print(f"  {doc}: {s:.6f}")

    # Sanity check: when both retrievers have identical peakedness, PR-RRF
    # collapses to plain RRF.
    print()
    print("Sanity check -- equal peakedness should match plain RRF:")
    eq_a = [("a", 2.0), ("b", 1.0)]
    eq_b = [("b", 4.0), ("a", 2.0)]
    pr   = dict(pr_rrf([eq_a, eq_b], K=2))
    plain = defaultdict(float)
    for r in (eq_a, eq_b):
        for rank, (doc, _) in enumerate(r, start=1):
            plain[doc] += 0.5 / (60 + rank)
    for doc in sorted(pr):
        print(f"  {doc}: PR-RRF={pr[doc]:.6f}  plain-RRF={plain[doc]:.6f}")
