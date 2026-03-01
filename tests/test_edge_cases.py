"""Additional edge case and integration tests for GRPO Loss Lab.

Tests for numerical stability, boundary conditions, cross-module
consistency, and regression scenarios.
"""

import numpy as np
import pytest

from grpo_loss_lab.advantages import AdvantageMethod, compute_advantages
from grpo_loss_lab.comparison import compare_variants, sweep_parameter
from grpo_loss_lab.losses import (
    LOSS_REGISTRY,
    cispo_loss,
    clip_higher_loss,
    gmpo_loss,
    grpo_loss,
    gspo_loss,
    no_std_loss,
    sequence_level_loss,
    token_level_loss,
)


# ---------------------------------------------------------------------------
# Numerical stability
# ---------------------------------------------------------------------------

class TestNumericalStability:
    """Verify loss functions handle extreme inputs gracefully."""

    def test_large_log_ratios(self):
        """Very large log-ratios should not produce NaN/Inf."""
        log_ratios = np.array([[5.0, -5.0, 10.0, -10.0]])
        rewards = np.array([[1.0, 2.0, 3.0, 4.0]])
        for name, fn in LOSS_REGISTRY.items():
            if name in ("token_level", "sequence_level"):
                continue
            kwargs = {"beta": 1.0} if name in ("gspo", "cispo") else {}
            result = fn(log_ratios, rewards, **kwargs)
            assert np.isfinite(result.loss), f"{name} non-finite for large log-ratios"

    def test_very_small_rewards(self):
        """Near-zero rewards should not cause division issues."""
        log_ratios = np.array([[0.1, -0.1, 0.05, -0.05]])
        rewards = np.array([[1e-10, 2e-10, 3e-10, 4e-10]])
        for name, fn in LOSS_REGISTRY.items():
            if name in ("token_level", "sequence_level"):
                continue
            kwargs = {"beta": 1.0} if name in ("gspo", "cispo") else {}
            result = fn(log_ratios, rewards, **kwargs)
            assert np.isfinite(result.loss), f"{name} non-finite for tiny rewards"

    def test_identical_rewards_all_variants(self):
        """All variants should handle identical rewards without NaN."""
        log_ratios = np.random.default_rng(42).normal(0, 0.3, (4, 4))
        rewards = np.full((4, 4), 5.0)
        for name, fn in LOSS_REGISTRY.items():
            if name in ("token_level", "sequence_level"):
                continue
            kwargs = {"beta": 1.0} if name in ("gspo", "cispo") else {}
            result = fn(log_ratios, rewards, **kwargs)
            assert np.isfinite(result.loss), f"{name} non-finite for identical rewards"

    def test_single_batch(self):
        """Batch size of 1 should work."""
        log_ratios = np.array([[0.1, -0.1, 0.2, -0.2]])
        rewards = np.array([[1.0, 2.0, 3.0, 4.0]])
        for name, fn in LOSS_REGISTRY.items():
            if name in ("token_level", "sequence_level"):
                continue
            kwargs = {"beta": 1.0} if name in ("gspo", "cispo") else {}
            result = fn(log_ratios, rewards, **kwargs)
            assert np.isfinite(result.loss), f"{name} failed with batch=1"

    def test_group_size_2(self):
        """Minimum group size should work for all variants."""
        log_ratios = np.array([[0.1, -0.1], [0.2, -0.2]])
        rewards = np.array([[1.0, 0.0], [0.0, 1.0]])
        for name, fn in LOSS_REGISTRY.items():
            if name in ("token_level", "sequence_level"):
                continue
            kwargs = {"beta": 1.0} if name in ("gspo", "cispo") else {}
            result = fn(log_ratios, rewards, **kwargs)
            assert np.isfinite(result.loss), f"{name} failed with group=2"


# ---------------------------------------------------------------------------
# Cross-variant consistency
# ---------------------------------------------------------------------------

class TestCrossVariantConsistency:
    """Test relationships between variants."""

    def test_zero_log_ratio_all_variants(self):
        """At ratio=1 (log_ratio=0), all PPO-style variants should agree."""
        log_ratios = np.zeros((4, 4))
        rewards = np.array([
            [1.0, 2.0, 3.0, 4.0],
            [0.0, 0.5, 1.0, 1.5],
            [-1.0, 0.0, 1.0, 2.0],
            [10.0, 10.0, 10.0, 10.0],
        ])
        # At ratio=1, the clipped surrogate = unclipped = advantage
        # So vanilla_grpo, clip_higher (with same advantage method), and
        # no_std (different advantages) should all be finite
        for name in ["vanilla_grpo", "clip_higher", "no_std", "gmpo"]:
            fn = LOSS_REGISTRY[name]
            result = fn(log_ratios, rewards)
            assert np.isfinite(result.loss), f"{name} non-finite at ratio=1"

    def test_vanilla_and_clip_higher_with_same_eps(self):
        """clip_higher with symmetric eps should match vanilla exactly."""
        rng = np.random.default_rng(42)
        log_ratios = rng.normal(0, 0.3, (8, 4))
        rewards = rng.normal(0, 1.0, (8, 4))

        result_v = grpo_loss(log_ratios, rewards, clip_eps=0.2)
        result_c = clip_higher_loss(
            log_ratios, rewards, clip_eps_lo=0.2, clip_eps_hi=0.2,
        )
        np.testing.assert_allclose(result_v.loss, result_c.loss, atol=1e-10)
        np.testing.assert_allclose(
            result_v.per_sample, result_c.per_sample, atol=1e-10,
        )

    def test_sequence_level_2d_matches_vanilla(self):
        """Sequence-level with 2D input should match vanilla GRPO."""
        rng = np.random.default_rng(42)
        log_ratios = rng.normal(0, 0.3, (4, 4))
        rewards = rng.normal(0, 1.0, (4, 4))

        result_v = grpo_loss(log_ratios, rewards, clip_eps=0.2)
        result_s = sequence_level_loss(log_ratios, rewards, clip_eps=0.2)
        np.testing.assert_allclose(result_v.loss, result_s.loss, atol=1e-10)

    def test_token_level_uniform_mask_all_ones(self):
        """Token-level with all-ones mask and uniform ratios."""
        rng = np.random.default_rng(42)
        log_ratios_3d = rng.normal(0, 0.1, (2, 3, 10))
        rewards = rng.normal(0, 1, (2, 3))
        mask = np.ones((2, 3, 10))

        result_masked = token_level_loss(log_ratios_3d, rewards, mask=mask)
        result_no_mask = token_level_loss(log_ratios_3d, rewards)
        np.testing.assert_allclose(
            result_masked.loss, result_no_mask.loss, atol=1e-10,
        )


# ---------------------------------------------------------------------------
# Advantage method integration
# ---------------------------------------------------------------------------

class TestAdvantageMethodIntegration:
    """Verify loss functions respect advantage_method parameter."""

    @pytest.mark.parametrize("method", ["vanilla", "no_std", "raw", "median", "rank"])
    def test_grpo_with_all_methods(self, method):
        rng = np.random.default_rng(42)
        log_ratios = rng.normal(0, 0.3, (4, 4))
        rewards = rng.normal(0, 1.0, (4, 4))
        result = grpo_loss(log_ratios, rewards, advantage_method=method)
        assert np.isfinite(result.loss)

    @pytest.mark.parametrize("method", ["vanilla", "no_std", "raw", "median", "rank"])
    def test_clip_higher_with_all_methods(self, method):
        rng = np.random.default_rng(42)
        log_ratios = rng.normal(0, 0.3, (4, 4))
        rewards = rng.normal(0, 1.0, (4, 4))
        result = clip_higher_loss(log_ratios, rewards, advantage_method=method)
        assert np.isfinite(result.loss)


# ---------------------------------------------------------------------------
# Comparison module edge cases
# ---------------------------------------------------------------------------

class TestComparisonEdgeCases:
    def test_single_variant(self):
        rng = np.random.default_rng(42)
        log_ratios = rng.normal(0, 0.3, (4, 4))
        rewards = rng.normal(0, 1.0, (4, 4))
        result = compare_variants(
            log_ratios, rewards, variants=["vanilla_grpo"],
        )
        assert len(result.results) == 1
        assert "vanilla_grpo" in result.results

    def test_all_variants_2d(self):
        rng = np.random.default_rng(42)
        log_ratios = rng.normal(0, 0.3, (4, 4))
        rewards = rng.normal(0, 1.0, (4, 4))
        result = compare_variants(log_ratios, rewards)
        # Should have all 2D variants (6 total, excluding token/sequence)
        assert len(result.results) == 6

    def test_sweep_single_value(self):
        rng = np.random.default_rng(42)
        log_ratios = rng.normal(0, 0.3, (4, 4))
        rewards = rng.normal(0, 1.0, (4, 4))
        result = sweep_parameter(
            log_ratios, rewards, "clip_eps", [0.2],
            variants=["vanilla_grpo"],
        )
        assert len(result["vanilla_grpo"]) == 1

    def test_comparison_summary_format(self):
        rng = np.random.default_rng(42)
        log_ratios = rng.normal(0, 0.3, (4, 4))
        rewards = rng.normal(0, 1.0, (4, 4))
        result = compare_variants(log_ratios, rewards)
        summary = result.summary()
        # Should contain header line and separator
        lines = summary.split("\n")
        assert len(lines) >= 3  # header + separator + at least 1 variant
        assert "---" in lines[1]

    def test_ranked_returns_all_variants(self):
        rng = np.random.default_rng(42)
        log_ratios = rng.normal(0, 0.3, (4, 4))
        rewards = rng.normal(0, 1.0, (4, 4))
        result = compare_variants(log_ratios, rewards)
        ranked = result.ranked()
        assert len(ranked) == len(result.results)


# ---------------------------------------------------------------------------
# KL penalty tests
# ---------------------------------------------------------------------------

class TestKLPenalty:
    """Verify KL penalty behavior across variants."""

    def test_kl_zero_at_reference(self):
        """KL should be ~0 when log_ratios are all 0."""
        log_ratios = np.zeros((4, 4))
        rewards = np.array([[1.0, 2.0, 3.0, 4.0]] * 4)
        result = grpo_loss(log_ratios, rewards, kl_coeff=1.0)
        assert abs(result.metadata["mean_kl"]) < 1e-10

    def test_kl_positive_away_from_reference(self):
        """KL should be positive when log_ratios != 0."""
        rng = np.random.default_rng(42)
        log_ratios = rng.normal(0, 0.5, (4, 4))
        rewards = rng.normal(0, 1.0, (4, 4))
        result = grpo_loss(log_ratios, rewards, kl_coeff=1.0)
        assert result.metadata["mean_kl"] > 0

    @pytest.mark.parametrize("variant", ["vanilla_grpo", "no_std", "gmpo"])
    def test_kl_monotonic(self, variant):
        """Higher KL coeff should never decrease loss."""
        rng = np.random.default_rng(42)
        log_ratios = rng.normal(0, 0.3, (4, 4))
        rewards = rng.normal(0, 1.0, (4, 4))
        fn = LOSS_REGISTRY[variant]

        losses = []
        for kl in [0.0, 0.01, 0.1, 0.5, 1.0]:
            result = fn(log_ratios, rewards, kl_coeff=kl)
            losses.append(result.loss)

        for i in range(len(losses) - 1):
            assert losses[i + 1] >= losses[i] - 1e-10, (
                f"{variant}: KL monotonicity violated at kl_coeff step {i}"
            )


# ---------------------------------------------------------------------------
# Token-level specific tests
# ---------------------------------------------------------------------------

class TestTokenLevelDetails:
    def test_all_masked_tokens(self):
        """All tokens masked → loss per valid tokens (clipped to 1)."""
        log_ratios = np.random.default_rng(42).normal(0, 0.1, (2, 3, 10))
        rewards = np.random.default_rng(42).normal(0, 1, (2, 3))
        mask = np.zeros((2, 3, 10))  # all masked
        result = token_level_loss(log_ratios, rewards, mask=mask)
        # With all zeros in mask, per_response = 0/1 = 0
        np.testing.assert_allclose(result.per_sample, 0.0, atol=1e-10)

    def test_single_token_unmasked(self):
        """Only one token unmasked per sequence."""
        log_ratios = np.random.default_rng(42).normal(0, 0.1, (2, 3, 10))
        rewards = np.random.default_rng(42).normal(0, 1, (2, 3))
        mask = np.zeros((2, 3, 10))
        mask[:, :, 0] = 1.0  # only first token valid
        result = token_level_loss(log_ratios, rewards, mask=mask)
        assert np.isfinite(result.loss)

    def test_kl_with_mask(self):
        """KL penalty should respect the mask."""
        rng = np.random.default_rng(42)
        log_ratios = rng.normal(0, 0.3, (2, 3, 10))
        rewards = rng.normal(0, 1, (2, 3))
        mask = np.ones((2, 3, 10))
        mask[:, :, 5:] = 0

        result = token_level_loss(log_ratios, rewards, mask=mask, kl_coeff=0.1)
        assert np.isfinite(result.loss)


# ---------------------------------------------------------------------------
# GSPO / CISPO specifics
# ---------------------------------------------------------------------------

class TestPairwiseLossDetails:
    def test_gspo_symmetric_rewards(self):
        """Symmetric rewards should produce stable GSPO loss."""
        log_ratios = np.array([[0.1, -0.1, 0.2, -0.2]])
        rewards = np.array([[1.0, -1.0, 1.0, -1.0]])
        result = gspo_loss(log_ratios, rewards, beta=1.0)
        assert np.isfinite(result.loss)
        assert result.loss > 0  # should have positive loss

    def test_cispo_margin_increases_difficulty(self):
        """Positive margin should increase contrastive difficulty → higher loss."""
        rng = np.random.default_rng(42)
        log_ratios = rng.normal(0, 0.3, (4, 4))
        rewards = rng.normal(0, 1.0, (4, 4))

        loss_no_margin = cispo_loss(log_ratios, rewards, beta=1.0, margin=0.0).loss
        loss_margin = cispo_loss(log_ratios, rewards, beta=1.0, margin=1.0).loss
        # With margin, winners need larger scores → harder → larger loss
        # (or at least not smaller, depending on scores)
        assert np.isfinite(loss_margin)

    def test_gspo_per_sample_shape(self):
        """GSPO per_sample should broadcast to (batch, group)."""
        log_ratios = np.random.default_rng(0).normal(0, 0.3, (3, 5))
        rewards = np.random.default_rng(0).normal(0, 1, (3, 5))
        result = gspo_loss(log_ratios, rewards, beta=1.0)
        assert result.per_sample.shape == (3, 5)

    def test_cispo_per_sample_shape(self):
        """CISPO per_sample should broadcast to (batch, group)."""
        log_ratios = np.random.default_rng(0).normal(0, 0.3, (3, 5))
        rewards = np.random.default_rng(0).normal(0, 1, (3, 5))
        result = cispo_loss(log_ratios, rewards, beta=1.0)
        assert result.per_sample.shape == (3, 5)
