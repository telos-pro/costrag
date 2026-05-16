"""Unit tests for two-channel score fusion."""

from __future__ import annotations

import pytest

from costrag.core.score import (
    min_fusion,
    normalize_per_query,
    softmin_fusion,
    weakest_channel_agreement,
)
from costrag.core.types import ChannelScore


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

    def test_tau_large_approaches_mean(self):
        s = ChannelScore(s_sem=0.9, s_kw=0.5)
        result = softmin_fusion(s, tau=100.0)
        assert result == pytest.approx((0.9 + 0.5) / 2, rel=0.05)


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
