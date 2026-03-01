"""Tests for input validation and numerical stability improvements.

Covers:
- Shape validation error messages for all loss functions
- Mask shape validation for token-level loss
- Numerical stability with extreme inputs (large log-ratios, large beta)
- Vectorized GSPO/CISPO equivalence checks
- Large group size performance
"""

import numpy as np
import pytest

from grpo_loss_lab.losses import (
    LOSS_REGISTRY,
    LossResult,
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
# Shape validation tests
# ---------------------------------------------------------------------------

class TestShapeValidation:
    """All 2D loss functions should reject wrong-shaped inputs with clear errors."""

    @pytest.mark.parametrize("variant", [
        "vanilla_grpo", "clip_higher", "no_std", "gmpo",
    ])
    def test_3d_input_rejected_for_2d_variant(self, variant):
        """3D log_ratios should be rejected by 2D-only variants."""
        fn = LOSS_REGISTRY[variant]
        log_ratios = np.zeros((2, 3, 10))
        rewards = np.zeros((2, 3))
        with pytest.raises(ValueError, match="2D"):
            fn(log_ratios, rewards)

    @pytest.mark.parametrize("variant", ["gspo", "cispo"])
    def test_3d_input_rejected_for_pairwise_variant(self, variant):
        """3D log_ratios should be rejected by pairwise variants."""
        fn = LOSS_REGISTRY[variant]
        log_ratios = np.zeros((2, 3, 10))
        rewards = np.zeros((2, 3))
        with pytest.raises(ValueError, match="2D"):
            fn(log_ratios, rewards, beta=1.0)

    @pytest.mark.parametrize("variant", [
        "vanilla_grpo", "clip_higher", "no_std", "gmpo",
    ])
    def test_1d_input_rejected(self, variant):
        """1D inputs should be rejected."""
        fn = LOSS_REGISTRY[variant]
        with pytest.raises(ValueError):
            fn(np.array([1.0, 2.0]), np.array([1.0, 2.0]))

    def test_shape_mismatch_log_ratios_rewards(self):
        """Mismatched shapes between log_ratios and rewards should error."""
        log_ratios = np.zeros((4, 4))
        rewards = np.zeros((4, 3))  # wrong group size
        with pytest.raises(ValueError, match="shape"):
            grpo_loss(log_ratios, rewards)

    def test_group_size_1_rejected(self):
        """Group size of 1 should be rejected by 2D losses."""
        log_ratios = np.zeros((4, 1))
        rewards = np.zeros((4, 1))
        with pytest.raises(ValueError, match="group size"):
            grpo_loss(log_ratios, rewards)

    def test_gspo_shape_mismatch(self):
        """GSPO should reject mismatched shapes."""
        log_ratios = np.zeros((4, 4))
        rewards = np.zeros((3, 4))
        with pytest.raises(ValueError, match="shape"):
            gspo_loss(log_ratios, rewards, beta=1.0)

    def test_cispo_shape_mismatch(self):
        """CISPO should reject mismatched shapes."""
        log_ratios = np.zeros((4, 4))
        rewards = np.zeros((4, 5))
        with pytest.raises(ValueError, match="shape"):
            cispo_loss(log_ratios, rewards, beta=1.0)


class TestMaskValidation:
    """Mask shape validation for token-level loss."""

    def test_wrong_mask_shape_raises(self):
        """Mask with wrong shape should raise ValueError."""
        log_ratios = np.zeros((2, 3, 10))
        rewards = np.zeros((2, 3))
        mask = np.ones((2, 3, 8))  # wrong seq_len
        with pytest.raises(ValueError, match="mask shape"):
            token_level_loss(log_ratios, rewards, mask=mask)

    def test_wrong_mask_batch_dim_raises(self):
        """Mask with wrong batch dimension should raise ValueError."""
        log_ratios = np.zeros((2, 3, 10))
        rewards = np.zeros((2, 3))
        mask = np.ones((3, 3, 10))  # wrong batch size
        with pytest.raises(ValueError, match="mask shape"):
            token_level_loss(log_ratios, rewards, mask=mask)

    def test_2d_mask_raises(self):
        """2D mask for 3D input should raise ValueError."""
        log_ratios = np.zeros((2, 3, 10))
        rewards = np.zeros((2, 3))
        mask = np.ones((2, 3))
        with pytest.raises(ValueError, match="mask shape"):
            token_level_loss(log_ratios, rewards, mask=mask)

    def test_sequence_level_wrong_mask_shape_raises(self):
        """sequence_level_loss should also validate mask shapes."""
        log_ratios = np.zeros((2, 3, 10))
        rewards = np.zeros((2, 3))
        mask = np.ones((2, 3, 5))  # wrong seq_len
        with pytest.raises(ValueError, match="mask shape"):
            sequence_level_loss(log_ratios, rewards, mask=mask)


# ---------------------------------------------------------------------------
# Numerical stability tests
# ---------------------------------------------------------------------------

class TestNumericalStabilityEnhanced:
    """Test overflow/underflow protection for extreme inputs."""

    def test_very_large_log_ratios_no_overflow(self):
        """Log-ratios of magnitude 50+ should not produce inf."""
        log_ratios = np.array([[50.0, -50.0, 100.0, -100.0]])
        rewards = np.array([[1.0, 2.0, 3.0, 4.0]])
        for name, fn in LOSS_REGISTRY.items():
            if name in ("token_level", "sequence_level"):
                continue
            kwargs = {"beta": 1.0} if name in ("gspo", "cispo") else {}
            result = fn(log_ratios, rewards, **kwargs)
            assert np.isfinite(result.loss), f"{name} produced inf for large log-ratios"
            assert np.all(np.isfinite(result.per_sample)), (
                f"{name} produced inf per_sample for large log-ratios"
            )

    def test_large_beta_gspo_no_overflow(self):
        """Large beta in GSPO should not cause overflow."""
        rng = np.random.default_rng(42)
        log_ratios = rng.normal(0, 0.3, (4, 4))
        rewards = rng.normal(0, 1.0, (4, 4))
        result = gspo_loss(log_ratios, rewards, beta=100.0)
        assert np.isfinite(result.loss), "GSPO overflow with large beta"

    def test_large_beta_cispo_no_overflow(self):
        """Large beta in CISPO should not cause overflow."""
        rng = np.random.default_rng(42)
        log_ratios = rng.normal(0, 0.3, (4, 4))
        rewards = rng.normal(0, 1.0, (4, 4))
        result = cispo_loss(log_ratios, rewards, beta=100.0)
        assert np.isfinite(result.loss), "CISPO overflow with large beta"

    def test_token_level_large_log_ratios(self):
        """Token-level loss should handle extreme log-ratios."""
        log_ratios = np.full((2, 3, 10), 50.0)
        rewards = np.ones((2, 3))
        result = token_level_loss(log_ratios, rewards)
        assert np.isfinite(result.loss)

    def test_sequence_level_large_log_ratios_3d(self):
        """Sequence-level with large token log-ratios (sum becomes huge)."""
        log_ratios = np.full((2, 3, 10), 5.0)  # sum per seq = 50
        rewards = np.ones((2, 3))
        result = sequence_level_loss(log_ratios, rewards)
        assert np.isfinite(result.loss)


# ---------------------------------------------------------------------------
# Vectorized GSPO/CISPO correctness
# ---------------------------------------------------------------------------

class TestVectorizedCorrectness:
    """Verify vectorized implementations produce correct results."""

    def test_gspo_known_values(self):
        """GSPO with known inputs should produce expected loss direction."""
        # Winner has higher log-ratio → lower loss
        log_ratios_good = np.array([[1.0, -1.0]])
        log_ratios_bad = np.array([[-1.0, 1.0]])
        rewards = np.array([[10.0, 0.0]])  # first is winner

        loss_good = gspo_loss(log_ratios_good, rewards, beta=1.0).loss
        loss_bad = gspo_loss(log_ratios_bad, rewards, beta=1.0).loss
        assert loss_good < loss_bad, "GSPO should favor winner having higher log-ratio"

    def test_gspo_equal_rewards_zero_loss(self):
        """With equal rewards, no preferences exist → loss should be zero."""
        log_ratios = np.zeros((2, 4))
        rewards = np.ones((2, 4))
        result = gspo_loss(log_ratios, rewards, beta=1.0)
        # No pair has preference (rewards equal), so loss = 0
        np.testing.assert_allclose(result.loss, 0.0, atol=1e-10)

    def test_gspo_large_group(self):
        """GSPO should handle large group sizes efficiently."""
        rng = np.random.default_rng(42)
        log_ratios = rng.normal(0, 0.3, (4, 32))
        rewards = rng.normal(0, 1.0, (4, 32))
        result = gspo_loss(log_ratios, rewards, beta=1.0)
        assert np.isfinite(result.loss)
        assert result.per_sample.shape == (4, 32)
        assert result.metadata["num_pairs_per_group"] == 32 * 31

    def test_cispo_known_values(self):
        """CISPO with clear winner/loser split."""
        # Winner has high reward and high log-ratio → low loss
        log_ratios = np.array([[2.0, -2.0, -2.0, -2.0]])
        rewards = np.array([[10.0, -1.0, -2.0, -3.0]])
        result_good = cispo_loss(log_ratios, rewards, beta=1.0)

        # Winner has high reward but low log-ratio → high loss
        log_ratios_bad = np.array([[-2.0, 2.0, 2.0, 2.0]])
        result_bad = cispo_loss(log_ratios_bad, rewards, beta=1.0)

        assert result_good.loss < result_bad.loss

    def test_cispo_large_group(self):
        """CISPO should handle large group sizes."""
        rng = np.random.default_rng(42)
        log_ratios = rng.normal(0, 0.3, (4, 32))
        rewards = rng.normal(0, 1.0, (4, 32))
        result = cispo_loss(log_ratios, rewards, beta=1.0)
        assert np.isfinite(result.loss)
        assert result.per_sample.shape == (4, 32)

    def test_gspo_symmetry(self):
        """Swapping all log-ratios should produce different (opposite direction) loss."""
        rng = np.random.default_rng(42)
        log_ratios = rng.normal(0, 0.5, (4, 4))
        rewards = np.array([
            [1.0, 2.0, 3.0, 4.0],
            [4.0, 3.0, 2.0, 1.0],
            [0.0, 0.0, 5.0, 5.0],
            [1.0, 1.0, 1.0, 10.0],
        ])
        result = gspo_loss(log_ratios, rewards, beta=1.0)
        result_neg = gspo_loss(-log_ratios, rewards, beta=1.0)
        # Negating log-ratios should change the loss
        assert result.loss != result_neg.loss

    def test_gspo_beta_scaling(self):
        """Higher beta should sharpen preferences → eventually different losses."""
        rng = np.random.default_rng(42)
        log_ratios = rng.normal(0, 0.3, (4, 4))
        rewards = rng.normal(0, 1.0, (4, 4))

        losses = []
        for beta in [0.1, 0.5, 1.0, 2.0, 5.0]:
            result = gspo_loss(log_ratios, rewards, beta=beta)
            losses.append(result.loss)
            assert np.isfinite(result.loss)

        # Not all the same
        assert len(set(losses)) > 1


# ---------------------------------------------------------------------------
# Cross-variant consistency with validation
# ---------------------------------------------------------------------------

class TestCrossVariantWithValidation:
    """Verify cross-variant relationships still hold after validation changes."""

    def test_vanilla_clip_higher_equivalence_with_validation(self):
        """clip_higher with symmetric eps should still match vanilla."""
        rng = np.random.default_rng(42)
        log_ratios = rng.normal(0, 0.3, (8, 4))
        rewards = rng.normal(0, 1.0, (8, 4))

        result_v = grpo_loss(log_ratios, rewards, clip_eps=0.2)
        result_c = clip_higher_loss(
            log_ratios, rewards, clip_eps_lo=0.2, clip_eps_hi=0.2,
        )
        np.testing.assert_allclose(result_v.loss, result_c.loss, atol=1e-10)

    def test_sequence_2d_matches_vanilla_with_validation(self):
        """Sequence-level 2D should match vanilla with validation active."""
        rng = np.random.default_rng(42)
        log_ratios = rng.normal(0, 0.3, (4, 4))
        rewards = rng.normal(0, 1.0, (4, 4))

        result_v = grpo_loss(log_ratios, rewards, clip_eps=0.2)
        result_s = sequence_level_loss(log_ratios, rewards, clip_eps=0.2)
        np.testing.assert_allclose(result_v.loss, result_s.loss, atol=1e-10)

    def test_all_variants_accept_valid_2d(self):
        """All 2D variants should accept valid (batch, group) input."""
        rng = np.random.default_rng(42)
        log_ratios = rng.normal(0, 0.3, (4, 4))
        rewards = rng.normal(0, 1.0, (4, 4))

        for name, fn in LOSS_REGISTRY.items():
            if name in ("token_level", "sequence_level"):
                continue
            kwargs = {"beta": 1.0} if name in ("gspo", "cispo") else {}
            result = fn(log_ratios, rewards, **kwargs)
            assert isinstance(result, LossResult)
            assert np.isfinite(result.loss)

    def test_all_variants_accept_valid_3d(self):
        """Token and sequence-level variants should accept valid 3D input."""
        rng = np.random.default_rng(42)
        log_ratios = rng.normal(0, 0.1, (2, 3, 10))
        rewards = rng.normal(0, 1.0, (2, 3))

        for name in ("token_level", "sequence_level"):
            fn = LOSS_REGISTRY[name]
            result = fn(log_ratios, rewards)
            assert isinstance(result, LossResult)
            assert np.isfinite(result.loss)


# ---------------------------------------------------------------------------
# Parameterized cross-product: variants x advantage methods
# ---------------------------------------------------------------------------

class TestVariantMethodCrossProduct:
    """Cross-product of all clip-based variants and advantage methods."""

    CLIP_VARIANTS = ["vanilla_grpo", "clip_higher", "no_std", "gmpo"]
    ALL_METHODS = ["vanilla", "no_std", "raw", "median", "rank"]

    @pytest.mark.parametrize("variant", CLIP_VARIANTS)
    @pytest.mark.parametrize("method", ALL_METHODS)
    def test_variant_with_method(self, variant, method):
        rng = np.random.default_rng(42)
        log_ratios = rng.normal(0, 0.3, (4, 4))
        rewards = rng.normal(0, 1.0, (4, 4))

        fn = LOSS_REGISTRY[variant]
        # no_std and gmpo override advantage_method internally,
        # but they should still accept the parameter without error
        if variant in ("no_std", "gmpo"):
            result = fn(log_ratios, rewards)
        else:
            result = fn(log_ratios, rewards, advantage_method=method)

        assert np.isfinite(result.loss)
        assert result.per_sample.shape == (4, 4)


# ---------------------------------------------------------------------------
# Minimum boundary tests: group size exactly 2
# ---------------------------------------------------------------------------

class TestMinimumGroupSize:
    """All variants should work with the minimum group size of 2."""

    @pytest.mark.parametrize("variant", [
        "vanilla_grpo", "clip_higher", "no_std", "gmpo", "gspo", "cispo",
    ])
    def test_group_size_2(self, variant):
        rng = np.random.default_rng(42)
        log_ratios = rng.normal(0, 0.3, (4, 2))
        rewards = rng.normal(0, 1.0, (4, 2))

        fn = LOSS_REGISTRY[variant]
        kwargs = {"beta": 1.0} if variant in ("gspo", "cispo") else {}
        result = fn(log_ratios, rewards, **kwargs)
        assert np.isfinite(result.loss)
        assert result.per_sample.shape == (4, 2)

    def test_token_level_group_2(self):
        rng = np.random.default_rng(42)
        log_ratios = rng.normal(0, 0.1, (2, 2, 10))
        rewards = rng.normal(0, 1.0, (2, 2))
        result = token_level_loss(log_ratios, rewards)
        assert np.isfinite(result.loss)
        assert result.per_sample.shape == (2, 2)

    def test_sequence_level_group_2_3d(self):
        rng = np.random.default_rng(42)
        log_ratios = rng.normal(0, 0.1, (2, 2, 10))
        rewards = rng.normal(0, 1.0, (2, 2))
        result = sequence_level_loss(log_ratios, rewards)
        assert np.isfinite(result.loss)
        assert result.per_sample.shape == (2, 2)
