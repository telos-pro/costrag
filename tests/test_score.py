"""Unit tests for channel score fusion."""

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
    def test_all_three_channels(self):
        s = ChannelScore(s_sem=0.8, s_kw=0.6, s_ans=0.7)
        assert min_fusion(s) == 0.6

    def test_two_channels_no_answerability(self):
        s = ChannelScore(s_sem=0.8, s_kw=0.6, s_ans=None)
        assert min_fusion(s) == 0.6

    def test_proxy_answerability_excluded(self):
        # is_proxy=True should make the answerability channel not count
        s = ChannelScore(s_sem=0.8, s_kw=0.6, s_ans=0.1, is_proxy=True)
        # min should be 0.6 (kw), not 0.1 (proxy)
        assert min_fusion(s) == 0.6


class TestSoftminFusion:
    def test_tau_zero_equals_min(self):
        s = ChannelScore(s_sem=0.8, s_kw=0.6, s_ans=0.7)
        assert softmin_fusion(s, tau=0.0) == pytest.approx(0.6)

    def test_tau_large_approaches_mean(self):
        s = ChannelScore(s_sem=0.9, s_kw=0.6, s_ans=0.6)
        result = softmin_fusion(s, tau=100.0)
        # With large tau, softmin should be near the arithmetic mean
        expected_mean = (0.9 + 0.6 + 0.6) / 3
        assert result == pytest.approx(expected_mean, rel=0.05)


class TestNormalizePerQuery:
    def test_empty(self):
        assert normalize_per_query([]) == []

    def test_simple_three_candidates(self):
        scores = [
            ChannelScore(s_sem=0.2, s_kw=0.5, s_ans=0.8),
            ChannelScore(s_sem=0.5, s_kw=0.7, s_ans=0.9),
            ChannelScore(s_sem=0.8, s_kw=0.9, s_ans=1.0),
        ]
        norm = normalize_per_query(scores)
        # Semantic channel: values 0.2, 0.5, 0.8 → 0.0, 0.5, 1.0
        assert norm[0].s_sem == pytest.approx(0.0)
        assert norm[1].s_sem == pytest.approx(0.5)
        assert norm[2].s_sem == pytest.approx(1.0)

    def test_constant_channel_centered_at_half(self):
        scores = [
            ChannelScore(s_sem=0.5, s_kw=0.3, s_ans=None),
            ChannelScore(s_sem=0.5, s_kw=0.7, s_ans=None),
        ]
        norm = normalize_per_query(scores)
        # s_sem is constant → both should be 0.5
        assert norm[0].s_sem == pytest.approx(0.5)
        assert norm[1].s_sem == pytest.approx(0.5)


class TestWeakestAgreement:
    def test_all_agree(self):
        top_k = [
            ChannelScore(s_sem=0.9, s_kw=0.5, s_ans=0.8),
            ChannelScore(s_sem=0.8, s_kw=0.4, s_ans=0.7),
            ChannelScore(s_sem=0.95, s_kw=0.6, s_ans=0.9),
        ]
        # All have kw as the weakest channel
        assert weakest_channel_agreement(top_k) == 1.0

    def test_split_disagreement(self):
        top_k = [
            ChannelScore(s_sem=0.3, s_kw=0.9, s_ans=0.9),   # sem weakest
            ChannelScore(s_sem=0.9, s_kw=0.3, s_ans=0.9),   # kw weakest
            ChannelScore(s_sem=0.9, s_kw=0.9, s_ans=0.3),   # ans weakest
        ]
        # Each rule weakest in 1/3 of cases → modal is 1/3
        assert weakest_channel_agreement(top_k) == pytest.approx(1 / 3)
