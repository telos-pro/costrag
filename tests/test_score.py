"""Unit tests for two-channel score fusion."""

from __future__ import annotations

import pytest

from costrag.core.score import (
    min_fusion,
    normalize_per_query,
    rrf,
    softmin_fusion,
    weakest_channel_agreement,
)
from costrag.core.types import ChannelScore


def test_rrf_uses_uniform_rank_votes():
    first = [("a", 100.0), ("b", 99.0)]
    second = [("b", 0.9), ("a", 0.1)]
    assert dict(rrf([first, second], K=2))["a"] == pytest.approx(
        dict(rrf([first, second], K=2))["b"]
    )


class TestMinFusion:
    def test_min_is_smaller_channel(self):
        assert min_fusion(ChannelScore(s_sem=0.8, s_kw=0.6)) == 0.6
        assert min_fusion(ChannelScore(s_sem=0.3, s_kw=0.9)) == 0.3

    def test_equal_channels(self):
        assert min_fusion(ChannelScore(s_sem=0.5, s_kw=0.5)) == 0.5


class TestSoftminFusion:
    def test_tau_zero_equals_min(self):
        s = ChannelScore(s_sem=0.8, s_kw=0.6)
        assert softmin_fusion(s, tau=0.0) == pytest.approx(0.6)

    def test_negative_tau_equals_min(self):
        s = ChannelScore(s_sem=0.8, s_kw=0.6)
        assert softmin_fusion(s, tau=-1.0) == pytest.approx(0.6)

    def test_tau_large_approaches_mean(self):
        s = ChannelScore(s_sem=0.9, s_kw=0.5)
        result = softmin_fusion(s, tau=100.0)
        assert result == pytest.approx((0.9 + 0.5) / 2, rel=0.05)

    def test_result_within_min_and_mean(self):
        # For any tau > 0 the result must lie in [min, mean].
        s = ChannelScore(s_sem=0.9, s_kw=0.3)
        lo, mean = 0.3, 0.6
        for tau in (0.01, 0.1, 0.5, 1.0, 5.0, 50.0):
            r = softmin_fusion(s, tau=tau)
            assert lo - 1e-9 <= r <= mean + 1e-9

    def test_monotone_increasing_in_tau(self):
        # Larger tau relaxes the conjunction → result increases toward mean.
        s = ChannelScore(s_sem=0.9, s_kw=0.3)
        vals = [softmin_fusion(s, tau=t) for t in (0.05, 0.2, 1.0, 10.0)]
        assert vals == sorted(vals)

    def test_equal_channels_tau_invariant(self):
        s = ChannelScore(s_sem=0.5, s_kw=0.5)
        for tau in (0.0, 0.1, 1.0, 100.0):
            assert softmin_fusion(s, tau=tau) == pytest.approx(0.5)


class TestNormalizePerQuery:
    def test_empty(self):
        assert normalize_per_query([]) == []

    def test_simple_three_candidates(self):
        scores = [
            ChannelScore(s_sem=0.2, s_kw=0.5),
            ChannelScore(s_sem=0.5, s_kw=0.7),
            ChannelScore(s_sem=0.8, s_kw=0.9),
        ]
        norm = normalize_per_query(scores)
        # Semantic channel: 0.2, 0.5, 0.8 → 0.0, 0.5, 1.0
        assert norm[0].s_sem == pytest.approx(0.0)
        assert norm[1].s_sem == pytest.approx(0.5)
        assert norm[2].s_sem == pytest.approx(1.0)

    def test_constant_channel_centered_at_half(self):
        scores = [
            ChannelScore(s_sem=0.5, s_kw=0.3),
            ChannelScore(s_sem=0.5, s_kw=0.7),
        ]
        norm = normalize_per_query(scores)
        # s_sem is constant → both normalize to 0.5
        assert norm[0].s_sem == pytest.approx(0.5)
        assert norm[1].s_sem == pytest.approx(0.5)


class TestWeakestAgreement:
    def test_all_agree(self):
        # kw is the binding (lower) channel for all three
        top_k = [
            ChannelScore(s_sem=0.9, s_kw=0.5),
            ChannelScore(s_sem=0.8, s_kw=0.4),
            ChannelScore(s_sem=0.95, s_kw=0.6),
        ]
        assert weakest_channel_agreement(top_k) == 1.0

    def test_split_disagreement(self):
        top_k = [
            ChannelScore(s_sem=0.3, s_kw=0.9),  # sem binding
            ChannelScore(s_sem=0.9, s_kw=0.3),  # kw binding
        ]
        # one of each → modal fraction is 1/2
        assert weakest_channel_agreement(top_k) == pytest.approx(0.5)

    def test_empty(self):
        assert weakest_channel_agreement([]) == 0.0
