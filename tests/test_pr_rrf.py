"""
Experiment: verify PR-RRF on synthetic dual-channel retrieval.

We simulate 4 query regimes that stress the mechanism we care about:

    LEX  -- BM25 finds the relevant doc near the top with a peaked score
            distribution; the dense retriever ranks it deep with a flat tail.
    SEM  -- Symmetric: dense is the clean signal, BM25 is the noisy one.
    BOTH -- Both retrievers find the relevant doc near the top, both peaked.
    HARD -- Both retrievers are flat and put the relevant doc deep.

For each query, both retrievers return their top-K from a shared corpus, so
they share ~50% of non-relevant documents at randomized ranks (realistic
overlap structure).

We compare four methods:
    BM25-only, Dense-only, plain (uniform-weight) RRF, PR-RRF.

We report Recall@10, MRR@10, nDCG@10 per regime and overall.

Expectation:
  - In LEX, PR-RRF tracks BM25-only (and beats plain RRF, which has to give
    half its vote to a flat-and-wrong dense retriever).
  - In SEM, the symmetric statement holds.
  - In BOTH, all fusion methods do well; PR-RRF should not underperform.
  - In HARD, no method does well -- but PR-RRF should not be worse than RRF.
  - Aggregate: PR-RRF >= plain RRF, with the gap concentrated in LEX/SEM.
"""

import math
import random
import statistics
from collections import defaultdict
from typing import List, Tuple

import numpy as np

from pr_rrf import pr_rrf

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
SEED = 42
CORPUS_SIZE = 200            # shared corpus -> ~50% distractor overlap at K=100
K = 100                      # top-K per retriever
K0 = 60                      # RRF smoothing
QUERIES_PER_REGIME = 1000
RELEVANT = "REL"

CORPUS = [RELEVANT] + [f"d{i:04d}" for i in range(CORPUS_SIZE - 1)]
DISTRACTORS = [d for d in CORPUS if d != RELEVANT]


# --------------------------------------------------------------------------
# Score profiles
# --------------------------------------------------------------------------
def peaked_scores(K: int) -> List[float]:
    """Sharp top-1, compressed tail. Yields kappa ~ 0.75."""
    return np.concatenate([[1.0], np.linspace(0.35, 0.25, K - 1)]).tolist()


def flat_scores(K: int) -> List[float]:
    """Narrow band across the top-K. Yields kappa ~ 0.07."""
    return np.linspace(1.0, 0.93, K).tolist()


# --------------------------------------------------------------------------
# Ranking construction
# --------------------------------------------------------------------------
def build_ranking(rel_rank: int, peaked: bool, rng: random.Random) -> List[Tuple[str, float]]:
    """Independent draw of K distractors from the shared corpus; place
    RELEVANT at rel_rank (1-indexed). Score profile is peaked or flat.
    """
    pool = DISTRACTORS.copy()
    rng.shuffle(pool)
    docs = pool[:K]
    if 1 <= rel_rank <= K:
        docs[rel_rank - 1] = RELEVANT
    scores = peaked_scores(K) if peaked else flat_scores(K)
    return list(zip(docs, scores))


def regime_query(regime: str, rng: random.Random):
    if regime == "LEX":
        r_b = rng.choice([1, 1, 2, 2, 3])
        r_e = rng.randint(15, 50)
        return build_ranking(r_b, True,  rng), build_ranking(r_e, False, rng)
    if regime == "SEM":
        r_b = rng.randint(15, 50)
        r_e = rng.choice([1, 1, 2, 2, 3])
        return build_ranking(r_b, False, rng), build_ranking(r_e, True,  rng)
    if regime == "BOTH":
        r_b = rng.choice([1, 2, 3, 4])
        r_e = rng.choice([1, 2, 3, 4])
        return build_ranking(r_b, True,  rng), build_ranking(r_e, True,  rng)
    if regime == "HARD":
        r_b = rng.randint(20, 80)
        r_e = rng.randint(20, 80)
        return build_ranking(r_b, False, rng), build_ranking(r_e, False, rng)
    raise ValueError(regime)


# --------------------------------------------------------------------------
# Baselines + metrics
# --------------------------------------------------------------------------
def plain_rrf(rankings, K=K, k0=K0):
    """Standard uniform-weight RRF."""
    fused = defaultdict(float)
    n = len(rankings)
    for r in rankings:
        for rank, (doc, _) in enumerate(r[:K], start=1):
            fused[doc] += (1.0 / n) / (k0 + rank)
    return sorted(fused.items(), key=lambda x: x[1], reverse=True)


def find_rank(ranking, doc):
    for i, (d, _) in enumerate(ranking):
        if d == doc:
            return i + 1
    return None


def query_metrics(ranking, doc, k=10):
    r = find_rank(ranking, doc)
    if r is None or r > k:
        return {"hit": 0.0, "rr": 0.0, "ndcg": 0.0}
    return {"hit": 1.0, "rr": 1.0 / r, "ndcg": 1.0 / math.log2(r + 1)}


# --------------------------------------------------------------------------
# Main loop
# --------------------------------------------------------------------------
REGIMES = ["LEX", "SEM", "BOTH", "HARD"]
METHODS = ["BM25", "Dense", "RRF", "PR-RRF"]


def main():
    rng = random.Random(SEED)
    np.random.seed(SEED)

    results = {m: {reg: [] for reg in REGIMES + ["ALL"]} for m in METHODS}

    for regime in REGIMES:
        for _ in range(QUERIES_PER_REGIME):
            bm25, dense = regime_query(regime, rng)
            fused = {
                "BM25":   bm25,
                "Dense":  dense,
                "RRF":    plain_rrf([bm25, dense]),
                "PR-RRF": pr_rrf([bm25, dense], K=K, k0=K0),
            }
            for m, rk in fused.items():
                metr = query_metrics(rk, RELEVANT, k=10)
                results[m][regime].append(metr)
                results[m]["ALL"].append(metr)

    # ---------- print table ----------
    def mean(lst, key):
        return statistics.mean(d[key] for d in lst) if lst else 0.0

    col_w = 24
    header_regimes = REGIMES + ["ALL"]
    print()
    print(f"PR-RRF synthetic verification  (queries/regime = {QUERIES_PER_REGIME}, K = {K}, k0 = {K0})")
    print("=" * (10 + col_w * len(header_regimes)))
    print(f"{'Method':<10}" + "".join(f"{reg:^{col_w}}" for reg in header_regimes))
    print(f"{'':<10}" + "".join(f"{'R@10':>7}{'MRR':>8}{'nDCG':>9}" for _ in header_regimes))
    print("-" * (10 + col_w * len(header_regimes)))
    for m in METHODS:
        row = f"{m:<10}"
        for reg in header_regimes:
            r10  = mean(results[m][reg], "hit")
            mrr  = mean(results[m][reg], "rr")
            ndcg = mean(results[m][reg], "ndcg")
            row += f"{r10:>7.3f}{mrr:>8.3f}{ndcg:>9.3f}"
        print(row)
    print("=" * (10 + col_w * len(header_regimes)))

    # ---------- per-regime delta vs plain RRF ----------
    print("\nPR-RRF minus plain RRF (positive = PR-RRF better):")
    print(f"{'Regime':<8}{'ΔR@10':>10}{'ΔMRR':>10}{'ΔnDCG':>10}")
    for reg in header_regimes:
        d_r10  = mean(results["PR-RRF"][reg], "hit")  - mean(results["RRF"][reg], "hit")
        d_mrr  = mean(results["PR-RRF"][reg], "rr")   - mean(results["RRF"][reg], "rr")
        d_ndcg = mean(results["PR-RRF"][reg], "ndcg") - mean(results["RRF"][reg], "ndcg")
        print(f"{reg:<8}{d_r10:>+10.3f}{d_mrr:>+10.3f}{d_ndcg:>+10.3f}")


if __name__ == "__main__":
    main()
