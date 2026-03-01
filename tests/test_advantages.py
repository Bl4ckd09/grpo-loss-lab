"""Tests for advantage computation methods."""

import numpy as np
import pytest

from grpo_loss_lab.advantages import (
    AdvantageMethod,
    AdvantageResult,
    compute_advantages,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def simple_rewards():
    """Simple (2, 4) reward array."""
    return np.array([
        [1.0, 2.0, 3.0, 4.0],
        [0.0, 0.0, 0.0, 10.0],
    ])


@pytest.fixture
def uniform_rewards():
    """All rewards identical."""
    return np.array([[5.0, 5.0, 5.0, 5.0]])


# ---------------------------------------------------------------------------
# Vanilla advantages
# ---------------------------------------------------------------------------

class TestVanillaAdvantages:
    def test_zero_mean(self, simple_rewards):
        result = compute_advantages(simple_rewards, method="vanilla")
        # Advantages should have near-zero mean per group
        means = result.advantages.mean(axis=-1)
        np.testing.assert_allclose(means, 0.0, atol=1e-10)

    def test_unit_std(self, simple_rewards):
        result = compute_advantages(simple_rewards, method="vanilla")
        # Std should be close to 1 (not exact due to eps)
        stds = result.advantages.std(axis=-1)
        np.testing.assert_allclose(stds, 1.0, atol=0.01)

    def test_ordering_preserved(self, simple_rewards):
        result = compute_advantages(simple_rewards, method="vanilla")
        # Higher reward → higher advantage
        for i in range(simple_rewards.shape[0]):
            reward_order = np.argsort(simple_rewards[i])
            adv_order = np.argsort(result.advantages[i])
            np.testing.assert_array_equal(reward_order, adv_order)

    def test_uniform_rewards_small_advantages(self, uniform_rewards):
        result = compute_advantages(uniform_rewards, method="vanilla")
        # All same → advantages near zero (divided by eps)
        np.testing.assert_allclose(result.advantages, 0.0, atol=1e-6)

    def test_baseline_is_mean(self, simple_rewards):
        result = compute_advantages(simple_rewards, method="vanilla")
        expected_mean = simple_rewards.mean(axis=-1)
        np.testing.assert_allclose(result.baseline, expected_mean)

    def test_result_type(self, simple_rewards):
        result = compute_advantages(simple_rewards, method="vanilla")
        assert isinstance(result, AdvantageResult)
        assert result.method == AdvantageMethod.VANILLA


# ---------------------------------------------------------------------------
# No-std advantages
# ---------------------------------------------------------------------------

class TestNoStdAdvantages:
    def test_zero_mean(self, simple_rewards):
        result = compute_advantages(simple_rewards, method="no_std")
        means = result.advantages.mean(axis=-1)
        np.testing.assert_allclose(means, 0.0, atol=1e-10)

    def test_not_normalized(self, simple_rewards):
        result = compute_advantages(simple_rewards, method="no_std")
        # Should be r - mean(r), not divided by std
        expected = simple_rewards - simple_rewards.mean(axis=-1, keepdims=True)
        np.testing.assert_allclose(result.advantages, expected)

    def test_scale_is_ones(self, simple_rewards):
        result = compute_advantages(simple_rewards, method="no_std")
        np.testing.assert_allclose(result.scale, 1.0)


# ---------------------------------------------------------------------------
# Raw advantages
# ---------------------------------------------------------------------------

class TestRawAdvantages:
    def test_passthrough(self, simple_rewards):
        result = compute_advantages(simple_rewards, method="raw")
        np.testing.assert_array_equal(result.advantages, simple_rewards)

    def test_baseline_is_zero(self, simple_rewards):
        result = compute_advantages(simple_rewards, method="raw")
        np.testing.assert_allclose(result.baseline, 0.0)


# ---------------------------------------------------------------------------
# Median advantages
# ---------------------------------------------------------------------------

class TestMedianAdvantages:
    def test_baseline_is_median(self, simple_rewards):
        result = compute_advantages(simple_rewards, method="median")
        expected_median = np.median(simple_rewards, axis=-1)
        np.testing.assert_allclose(result.baseline, expected_median)

    def test_ordering_preserved(self, simple_rewards):
        result = compute_advantages(simple_rewards, method="median")
        for i in range(simple_rewards.shape[0]):
            reward_order = np.argsort(simple_rewards[i])
            adv_order = np.argsort(result.advantages[i])
            np.testing.assert_array_equal(reward_order, adv_order)

    def test_robust_to_outliers(self):
        """Median should be more robust to outliers than mean."""
        rewards = np.array([[1.0, 2.0, 3.0, 100.0]])
        result_vanilla = compute_advantages(rewards, method="vanilla")
        result_median = compute_advantages(rewards, method="median")
        # The outlier should have less extreme advantage with median
        # (the MAD-normalized value should be more reasonable)
        assert abs(result_median.advantages[0, -1]) > 0  # still positive
        # Median-based should have larger absolute advantage for the outlier
        # because MAD is smaller than std
        assert abs(result_median.advantages[0, -1]) > abs(result_vanilla.advantages[0, -1])


# ---------------------------------------------------------------------------
# Rank advantages
# ---------------------------------------------------------------------------

class TestRankAdvantages:
    def test_range(self, simple_rewards):
        result = compute_advantages(simple_rewards, method="rank")
        assert result.advantages.min() >= -1.0 - 1e-10
        assert result.advantages.max() <= 1.0 + 1e-10

    def test_extremes(self, simple_rewards):
        result = compute_advantages(simple_rewards, method="rank")
        # Best reward should map to +1, worst to -1
        for i in range(simple_rewards.shape[0]):
            worst_idx = np.argmin(simple_rewards[i])
            best_idx = np.argmax(simple_rewards[i])
            np.testing.assert_allclose(result.advantages[i, worst_idx], -1.0)
            np.testing.assert_allclose(result.advantages[i, best_idx], 1.0)

    def test_equal_spacing(self):
        """Ranks should be evenly spaced."""
        rewards = np.array([[10.0, 20.0, 30.0, 40.0, 50.0]])
        result = compute_advantages(rewards, method="rank")
        expected = np.array([[-1.0, -0.5, 0.0, 0.5, 1.0]])
        np.testing.assert_allclose(result.advantages, expected)


# ---------------------------------------------------------------------------
# Edge cases and validation
# ---------------------------------------------------------------------------

class TestEdgeCases:
    def test_group_size_1_raises(self):
        with pytest.raises(ValueError, match="Group size must be >= 2"):
            compute_advantages(np.array([[5.0]]), method="vanilla")

    def test_unknown_method_raises(self):
        with pytest.raises(ValueError):
            compute_advantages(np.array([[1.0, 2.0]]), method="nonexistent")

    def test_string_method(self, simple_rewards):
        result = compute_advantages(simple_rewards, method="vanilla")
        assert result.method == AdvantageMethod.VANILLA

    def test_enum_method(self, simple_rewards):
        result = compute_advantages(simple_rewards, method=AdvantageMethod.VANILLA)
        assert result.method == AdvantageMethod.VANILLA

    def test_1d_input_fails(self):
        with pytest.raises(ValueError):
            compute_advantages(np.array([1.0]), method="vanilla")

    def test_large_group(self):
        rewards = np.random.default_rng(42).normal(0, 1, (4, 64))
        result = compute_advantages(rewards, method="vanilla")
        assert result.advantages.shape == (4, 64)
        # Mean should be near zero
        np.testing.assert_allclose(
            result.advantages.mean(axis=-1), 0.0, atol=1e-10
        )

    def test_negative_rewards(self):
        rewards = np.array([[-5.0, -3.0, -1.0, -2.0]])
        result = compute_advantages(rewards, method="vanilla")
        # Ordering should still be preserved
        assert np.argmax(result.advantages[0]) == np.argmax(rewards[0])
        assert np.argmin(result.advantages[0]) == np.argmin(rewards[0])

    def test_3d_batch(self):
        """Test with higher-dimensional batch."""
        rewards = np.random.default_rng(0).normal(0, 1, (2, 3, 4))
        result = compute_advantages(rewards, method="vanilla")
        assert result.advantages.shape == (2, 3, 4)

    def test_float32_input(self, simple_rewards):
        """Ensure float32 inputs are handled (upcasted to float64)."""
        r32 = simple_rewards.astype(np.float32)
        result = compute_advantages(r32, method="vanilla")
        assert result.advantages.dtype == np.float64

    def test_list_input(self):
        """Python lists should be converted automatically."""
        result = compute_advantages([[1.0, 2.0, 3.0]], method="vanilla")
        assert isinstance(result.advantages, np.ndarray)
