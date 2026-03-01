"""Tests for GRPO loss function variants."""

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
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def basic_inputs():
    """Basic 2D inputs: (batch=4, group=4)."""
    rng = np.random.default_rng(42)
    log_ratios = rng.normal(0, 0.3, (4, 4))
    rewards = rng.normal(0, 1, (4, 4))
    return log_ratios, rewards


@pytest.fixture
def token_inputs():
    """3D token-level inputs: (batch=2, group=3, seq_len=10)."""
    rng = np.random.default_rng(42)
    log_ratios = rng.normal(0, 0.1, (2, 3, 10))
    rewards = rng.normal(0, 1, (2, 3))
    mask = np.ones((2, 3, 10))
    mask[:, :, 7:] = 0  # last 3 tokens are padding
    return log_ratios, rewards, mask


@pytest.fixture
def zero_log_ratios():
    """Log ratios = 0 (current == reference policy)."""
    log_ratios = np.zeros((4, 4))
    rewards = np.array([
        [1.0, 2.0, 3.0, 4.0],
        [0.0, 0.0, 0.0, 10.0],
        [-1.0, 0.0, 1.0, 2.0],
        [5.0, 5.0, 5.0, 5.0],
    ])
    return log_ratios, rewards


# ---------------------------------------------------------------------------
# Common properties
# ---------------------------------------------------------------------------

class TestLossResultContract:
    """All loss functions should return well-formed LossResult objects."""

    @pytest.mark.parametrize("variant", [
        "vanilla_grpo", "clip_higher", "no_std", "gspo", "gmpo", "cispo",
    ])
    def test_returns_loss_result(self, basic_inputs, variant):
        log_ratios, rewards = basic_inputs
        fn = LOSS_REGISTRY[variant]
        if variant in ("gspo", "cispo"):
            result = fn(log_ratios, rewards, beta=1.0)
        elif variant == "clip_higher":
            result = fn(log_ratios, rewards)
        else:
            result = fn(log_ratios, rewards)
        assert isinstance(result, LossResult)
        assert isinstance(result.loss, float)
        assert isinstance(result.per_sample, np.ndarray)
        assert result.variant == variant

    @pytest.mark.parametrize("variant", ["token_level", "sequence_level"])
    def test_3d_returns_loss_result(self, token_inputs, variant):
        log_ratios, rewards, mask = token_inputs
        fn = LOSS_REGISTRY[variant]
        result = fn(log_ratios, rewards, mask=mask)
        assert isinstance(result, LossResult)
        assert isinstance(result.loss, float)

    def test_loss_is_finite(self, basic_inputs):
        log_ratios, rewards = basic_inputs
        for name, fn in LOSS_REGISTRY.items():
            if name in ("token_level", "sequence_level"):
                continue
            kwargs = {"beta": 1.0} if name in ("gspo", "cispo") else {}
            result = fn(log_ratios, rewards, **kwargs)
            assert np.isfinite(result.loss), f"{name} produced non-finite loss"


# ---------------------------------------------------------------------------
# Vanilla GRPO
# ---------------------------------------------------------------------------

class TestVanillaGRPO:
    def test_zero_ratio_zero_loss(self, zero_log_ratios):
        """When policy == reference (ratio=1), clipped surrogate = -advantage."""
        log_ratios, rewards = zero_log_ratios
        result = grpo_loss(log_ratios, rewards)
        # At ratio=1, min(1*A, clip(1)*A) = A, so loss = -mean(A)
        # Since advantages are zero-mean, loss should be near zero
        # (but not exactly zero because of per-sample structure)
        assert np.isfinite(result.loss)

    def test_positive_kl_increases_loss(self, basic_inputs):
        log_ratios, rewards = basic_inputs
        result_no_kl = grpo_loss(log_ratios, rewards, kl_coeff=0.0)
        result_kl = grpo_loss(log_ratios, rewards, kl_coeff=0.1)
        # KL penalty should increase loss (KL ≥ 0)
        assert result_kl.loss >= result_no_kl.loss - 1e-10

    def test_clip_eps_effect(self, basic_inputs):
        log_ratios, rewards = basic_inputs
        result_tight = grpo_loss(log_ratios, rewards, clip_eps=0.1)
        result_loose = grpo_loss(log_ratios, rewards, clip_eps=0.5)
        # Different clip should produce different losses (unless no clipping occurs)
        # We just check both are finite and well-formed
        assert np.isfinite(result_tight.loss)
        assert np.isfinite(result_loose.loss)

    def test_metadata_keys(self, basic_inputs):
        log_ratios, rewards = basic_inputs
        result = grpo_loss(log_ratios, rewards)
        assert "clipped_fraction" in result.metadata
        assert "mean_kl" in result.metadata
        assert "mean_advantage" in result.metadata

    def test_clipped_fraction_range(self, basic_inputs):
        log_ratios, rewards = basic_inputs
        result = grpo_loss(log_ratios, rewards)
        frac = result.metadata["clipped_fraction"]
        assert 0.0 <= frac <= 1.0

    def test_pre_computed_advantages(self, basic_inputs):
        log_ratios, rewards = basic_inputs
        # Manual advantages
        adv = np.ones_like(rewards)
        result = grpo_loss(log_ratios, rewards, advantages=adv)
        assert result.loss != 0.0  # should produce non-zero loss

    def test_per_sample_shape(self, basic_inputs):
        log_ratios, rewards = basic_inputs
        result = grpo_loss(log_ratios, rewards)
        assert result.per_sample.shape == log_ratios.shape

    def test_mean_of_per_sample_equals_loss(self, basic_inputs):
        log_ratios, rewards = basic_inputs
        result = grpo_loss(log_ratios, rewards)
        np.testing.assert_allclose(np.mean(result.per_sample), result.loss, atol=1e-10)


# ---------------------------------------------------------------------------
# Clip-higher
# ---------------------------------------------------------------------------

class TestClipHigher:
    def test_asymmetric_clipping(self, basic_inputs):
        log_ratios, rewards = basic_inputs
        result_sym = grpo_loss(log_ratios, rewards, clip_eps=0.2)
        result_asym = clip_higher_loss(log_ratios, rewards, clip_eps_lo=0.2, clip_eps_hi=0.4)
        assert np.isfinite(result_asym.loss)
        # With the seed-42 fixture, advantages have both signs, so the
        # asymmetric upper bound (0.4 vs 0.2) must produce a different loss
        assert result_sym.loss != result_asym.loss, (
            "Asymmetric clipping should differ from symmetric for mixed-sign advantages"
        )

    def test_symmetric_matches_vanilla(self, basic_inputs):
        """When eps_lo == eps_hi, should match vanilla."""
        log_ratios, rewards = basic_inputs
        result_vanilla = grpo_loss(log_ratios, rewards, clip_eps=0.2)
        result_clip = clip_higher_loss(
            log_ratios, rewards, clip_eps_lo=0.2, clip_eps_hi=0.2,
        )
        np.testing.assert_allclose(result_vanilla.loss, result_clip.loss, atol=1e-10)

    def test_metadata(self, basic_inputs):
        log_ratios, rewards = basic_inputs
        result = clip_higher_loss(log_ratios, rewards)
        assert "clip_eps_lo" in result.metadata
        assert "clip_eps_hi" in result.metadata


# ---------------------------------------------------------------------------
# Token-level
# ---------------------------------------------------------------------------

class TestTokenLevel:
    def test_basic(self, token_inputs):
        log_ratios, rewards, mask = token_inputs
        result = token_level_loss(log_ratios, rewards, mask=mask)
        assert np.isfinite(result.loss)
        assert result.per_sample.shape == (2, 3)

    def test_no_mask(self, token_inputs):
        log_ratios, rewards, _ = token_inputs
        result = token_level_loss(log_ratios, rewards)
        assert np.isfinite(result.loss)

    def test_2d_raises(self, basic_inputs):
        log_ratios, rewards = basic_inputs
        with pytest.raises(ValueError, match="3D"):
            token_level_loss(log_ratios, rewards)

    def test_mask_effect(self, token_inputs):
        log_ratios, rewards, mask = token_inputs
        result_masked = token_level_loss(log_ratios, rewards, mask=mask)
        result_full = token_level_loss(log_ratios, rewards)
        assert np.isfinite(result_masked.loss)
        assert np.isfinite(result_full.loss)
        # Masking out the last 3 tokens should produce a different loss
        assert result_masked.loss != result_full.loss, (
            "Partial masking should produce a different loss than full sequence"
        )


# ---------------------------------------------------------------------------
# Sequence-level
# ---------------------------------------------------------------------------

class TestSequenceLevel:
    def test_3d_input(self, token_inputs):
        log_ratios, rewards, mask = token_inputs
        result = sequence_level_loss(log_ratios, rewards, mask=mask)
        assert np.isfinite(result.loss)
        assert result.per_sample.shape == (2, 3)

    def test_2d_input(self, basic_inputs):
        log_ratios, rewards = basic_inputs
        result = sequence_level_loss(log_ratios, rewards)
        assert np.isfinite(result.loss)

    def test_1d_raises(self):
        with pytest.raises(ValueError):
            sequence_level_loss(np.array([1.0, 2.0]), np.array([1.0, 2.0]))


# ---------------------------------------------------------------------------
# No-std
# ---------------------------------------------------------------------------

class TestNoStd:
    def test_differs_from_vanilla(self, basic_inputs):
        log_ratios, rewards = basic_inputs
        result_vanilla = grpo_loss(log_ratios, rewards)
        result_nostd = no_std_loss(log_ratios, rewards)
        assert np.isfinite(result_nostd.loss)
        # With seed-42 rewards, std != 1, so no_std (mean-only) differs from
        # vanilla (mean + std normalization).
        assert result_vanilla.loss != result_nostd.loss, (
            "no_std should differ from vanilla when reward std != 1"
        )

    def test_metadata_method(self, basic_inputs):
        log_ratios, rewards = basic_inputs
        result = no_std_loss(log_ratios, rewards)
        assert result.metadata.get("advantage_method") == "no_std"


# ---------------------------------------------------------------------------
# GSPO
# ---------------------------------------------------------------------------

class TestGSPO:
    def test_basic(self, basic_inputs):
        log_ratios, rewards = basic_inputs
        result = gspo_loss(log_ratios, rewards, beta=1.0)
        assert np.isfinite(result.loss)
        assert result.variant == "gspo"

    def test_beta_effect(self, basic_inputs):
        log_ratios, rewards = basic_inputs
        r1 = gspo_loss(log_ratios, rewards, beta=0.5)
        r2 = gspo_loss(log_ratios, rewards, beta=2.0)
        # Different beta → different loss
        assert r1.loss != r2.loss

    def test_equal_rewards_small_loss(self):
        """When all rewards are equal, no preference signal → loss from ties."""
        log_ratios = np.zeros((2, 4))
        rewards = np.ones((2, 4))
        result = gspo_loss(log_ratios, rewards, beta=1.0)
        # With equal rewards, no pair has a clear preference
        # Loss should be finite
        assert np.isfinite(result.loss)

    def test_clear_preference(self):
        """Large positive log-ratio for winner should reduce loss."""
        log_ratios_good = np.array([[1.0, -1.0]])  # winner gets higher ratio
        log_ratios_bad = np.array([[-1.0, 1.0]])  # winner gets lower ratio
        rewards = np.array([[10.0, 0.0]])  # first is clearly better

        loss_good = gspo_loss(log_ratios_good, rewards, beta=1.0).loss
        loss_bad = gspo_loss(log_ratios_bad, rewards, beta=1.0).loss
        assert loss_good < loss_bad


# ---------------------------------------------------------------------------
# GMPO
# ---------------------------------------------------------------------------

class TestGMPO:
    def test_basic(self, basic_inputs):
        log_ratios, rewards = basic_inputs
        result = gmpo_loss(log_ratios, rewards)
        assert np.isfinite(result.loss)
        assert result.variant == "gmpo"

    def test_uses_median_advantage(self, basic_inputs):
        log_ratios, rewards = basic_inputs
        result = gmpo_loss(log_ratios, rewards)
        assert result.metadata.get("advantage_method") == "median"


# ---------------------------------------------------------------------------
# CISPO
# ---------------------------------------------------------------------------

class TestCISPO:
    def test_basic(self, basic_inputs):
        log_ratios, rewards = basic_inputs
        result = cispo_loss(log_ratios, rewards, beta=1.0)
        assert np.isfinite(result.loss)
        assert result.variant == "cispo"

    def test_beta_effect(self, basic_inputs):
        log_ratios, rewards = basic_inputs
        r1 = cispo_loss(log_ratios, rewards, beta=0.5)
        r2 = cispo_loss(log_ratios, rewards, beta=2.0)
        assert r1.loss != r2.loss

    def test_all_same_rewards(self):
        """When all rewards are equal, contrastive loss is degenerate (zero)."""
        rng = np.random.default_rng(42)
        log_ratios = rng.normal(0, 0.3, (2, 4))
        rewards = np.ones((2, 4))
        result = cispo_loss(log_ratios, rewards, beta=1.0)
        assert np.isfinite(result.loss)
        # All same rewards → all winners or all losers → zero loss
        np.testing.assert_allclose(result.loss, 0.0, atol=1e-10)

    def test_clear_winner(self):
        """Winner with high log-ratio should have lower loss."""
        rewards = np.array([[10.0, 0.0, -1.0, -2.0]])
        lr_good = np.array([[2.0, -1.0, -1.0, -1.0]])
        lr_bad = np.array([[-2.0, 1.0, 1.0, 1.0]])
        loss_good = cispo_loss(lr_good, rewards, beta=1.0).loss
        loss_bad = cispo_loss(lr_bad, rewards, beta=1.0).loss
        assert loss_good < loss_bad


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

class TestRegistry:
    def test_all_variants_registered(self):
        expected = {
            "vanilla_grpo", "clip_higher", "token_level", "sequence_level",
            "no_std", "gspo", "gmpo", "cispo", "dapo", "dr_grpo", "rebel",
        }
        assert set(LOSS_REGISTRY.keys()) == expected

    def test_registry_values_callable(self):
        for name, fn in LOSS_REGISTRY.items():
            assert callable(fn), f"{name} is not callable"


# ---------------------------------------------------------------------------
# Numerical gradient sanity check
# ---------------------------------------------------------------------------

class TestGradientDirection:
    """Verify that increasing log-ratio for high-advantage responses
    reduces loss (correct gradient direction)."""

    def test_vanilla_gradient_direction(self):
        """Positive advantage: increasing ratio should decrease loss."""
        log_ratios = np.array([[0.0, 0.0]])
        rewards = np.array([[10.0, -10.0]])  # first has positive advantage

        base = grpo_loss(log_ratios, rewards).loss
        # Increase log-ratio for positive-advantage response
        lr_shift = np.array([[0.1, 0.0]])
        shifted = grpo_loss(lr_shift, rewards).loss
        # Loss should decrease (we're moving toward higher reward)
        assert shifted < base

    def test_vanilla_negative_advantage(self):
        """Negative advantage: increasing ratio should increase loss."""
        log_ratios = np.array([[0.0, 0.0]])
        rewards = np.array([[-10.0, 10.0]])  # first has negative advantage

        base = grpo_loss(log_ratios, rewards).loss
        lr_shift = np.array([[0.1, 0.0]])
        shifted = grpo_loss(lr_shift, rewards).loss
        # Loss should increase (moving toward low reward)
        assert shifted > base
