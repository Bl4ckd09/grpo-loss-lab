"""Tests for comparison and sweep utilities."""

import numpy as np
import pytest

from grpo_loss_lab.comparison import ComparisonResult, compare_variants, sweep_parameter
from grpo_loss_lab.losses import LOSS_REGISTRY


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def basic_inputs():
    rng = np.random.default_rng(123)
    log_ratios = rng.normal(0, 0.3, (4, 4))
    rewards = rng.normal(0, 1, (4, 4))
    return log_ratios, rewards


@pytest.fixture
def token_inputs():
    rng = np.random.default_rng(123)
    log_ratios = rng.normal(0, 0.1, (2, 3, 8))
    rewards = rng.normal(0, 1, (2, 3))
    return log_ratios, rewards


# ---------------------------------------------------------------------------
# compare_variants
# ---------------------------------------------------------------------------

class TestCompareVariants:
    def test_default_2d(self, basic_inputs):
        log_ratios, rewards = basic_inputs
        result = compare_variants(log_ratios, rewards)
        assert isinstance(result, ComparisonResult)
        # Should include all 2D-compatible variants
        assert "vanilla_grpo" in result.results
        assert "gspo" in result.results
        # Should exclude token/sequence level
        assert "token_level" not in result.results
        assert "sequence_level" not in result.results

    def test_default_3d(self, token_inputs):
        log_ratios, rewards = token_inputs
        result = compare_variants(log_ratios, rewards)
        # 3D includes all variants
        assert "token_level" in result.results
        assert "sequence_level" in result.results
        assert "vanilla_grpo" in result.results

    def test_select_variants(self, basic_inputs):
        log_ratios, rewards = basic_inputs
        result = compare_variants(
            log_ratios, rewards,
            variants=["vanilla_grpo", "no_std"],
        )
        assert set(result.results.keys()) == {"vanilla_grpo", "no_std"}

    def test_unknown_variant_raises(self, basic_inputs):
        log_ratios, rewards = basic_inputs
        with pytest.raises(ValueError, match="Unknown variant"):
            compare_variants(log_ratios, rewards, variants=["nonexistent"])

    def test_losses_dict(self, basic_inputs):
        log_ratios, rewards = basic_inputs
        result = compare_variants(log_ratios, rewards)
        losses = result.losses()
        assert isinstance(losses, dict)
        for name, val in losses.items():
            assert isinstance(val, float)
            assert np.isfinite(val)

    def test_ranked(self, basic_inputs):
        log_ratios, rewards = basic_inputs
        result = compare_variants(log_ratios, rewards)
        ranked = result.ranked(ascending=True)
        # Should be sorted ascending
        values = [v for _, v in ranked]
        assert values == sorted(values)

    def test_ranked_descending(self, basic_inputs):
        log_ratios, rewards = basic_inputs
        result = compare_variants(log_ratios, rewards)
        ranked = result.ranked(ascending=False)
        values = [v for _, v in ranked]
        assert values == sorted(values, reverse=True)

    def test_summary_string(self, basic_inputs):
        log_ratios, rewards = basic_inputs
        result = compare_variants(log_ratios, rewards)
        summary = result.summary()
        assert isinstance(summary, str)
        assert "vanilla_grpo" in summary
        assert "Loss" in summary

    def test_inputs_stored(self, basic_inputs):
        log_ratios, rewards = basic_inputs
        result = compare_variants(log_ratios, rewards)
        np.testing.assert_array_equal(result.inputs["log_ratios"], log_ratios)
        np.testing.assert_array_equal(result.inputs["rewards"], rewards)

    def test_inputs_are_copies(self, basic_inputs):
        log_ratios, rewards = basic_inputs
        result = compare_variants(log_ratios, rewards)
        # Stored inputs should be copies, not references
        log_ratios[0, 0] = 999.0
        assert result.inputs["log_ratios"][0, 0] != 999.0

    def test_extra_kwargs(self, basic_inputs):
        log_ratios, rewards = basic_inputs
        result = compare_variants(
            log_ratios, rewards,
            variants=["clip_higher"],
            extra_kwargs={"clip_higher": {"clip_eps_hi": 0.5}},
        )
        assert result.results["clip_higher"].metadata["clip_eps_hi"] == 0.5

    def test_kl_coeff_propagates(self, basic_inputs):
        log_ratios, rewards = basic_inputs
        r0 = compare_variants(log_ratios, rewards, kl_coeff=0.0)
        r1 = compare_variants(log_ratios, rewards, kl_coeff=0.5)
        # Loss with KL should be >= loss without
        for name in r0.results:
            if name in ("gspo", "cispo"):
                continue  # These don't use kl_coeff directly
            assert r1.results[name].loss >= r0.results[name].loss - 1e-10

    def test_mask_passed_as_validated_array(self, token_inputs):
        """Mask should be validated (coerced to ndarray) before dispatch."""
        log_ratios, rewards = token_inputs
        # Pass mask as a plain Python list – _validate_array will coerce to ndarray
        mask_list = np.ones_like(log_ratios).tolist()
        result = compare_variants(
            log_ratios, rewards,
            variants=["token_level"],
            mask=mask_list,
        )
        assert "token_level" in result.results
        assert np.isfinite(result.results["token_level"].loss)

    def test_mask_shape_mismatch_raises(self, token_inputs):
        """Mask with wrong shape must raise ValueError, not silently broadcast."""
        log_ratios, rewards = token_inputs
        # (batch, group, 1) would silently broadcast without the check
        bad_mask = np.ones((*log_ratios.shape[:2], 1))
        with pytest.raises(ValueError, match="mask shape.*does not match"):
            compare_variants(
                log_ratios, rewards,
                variants=["token_level"],
                mask=bad_mask,
            )

    def test_mask_shape_2d_mismatch_raises(self, token_inputs):
        """A 2D mask for 3D log_ratios must raise ValueError."""
        log_ratios, rewards = token_inputs
        bad_mask = np.ones(log_ratios.shape[:2])
        with pytest.raises(ValueError, match="mask shape.*does not match"):
            compare_variants(
                log_ratios, rewards,
                variants=["token_level"],
                mask=bad_mask,
            )

    def test_skipped_variants_warns_when_user_requested(self, basic_inputs):
        """Requesting token/sequence-level with 2D input emits a warning."""
        log_ratios, rewards = basic_inputs  # 2D
        with pytest.warns(UserWarning, match="Skipped variants"):
            compare_variants(
                log_ratios, rewards,
                variants=["vanilla_grpo", "token_level"],
            )

    def test_skipped_variants_no_warn_when_auto(self, basic_inputs):
        """Auto-selected variants (None) should not warn on skipped."""
        log_ratios, rewards = basic_inputs  # 2D
        import warnings as _w
        with _w.catch_warnings():
            _w.simplefilter("error")
            # Should not raise – auto selection excludes token/seq level
            compare_variants(log_ratios, rewards)


# ---------------------------------------------------------------------------
# sweep_parameter
# ---------------------------------------------------------------------------

class TestSweepParameter:
    def test_clip_eps_sweep(self, basic_inputs):
        log_ratios, rewards = basic_inputs
        values = [0.1, 0.2, 0.3, 0.4]
        result = sweep_parameter(
            log_ratios, rewards,
            "clip_eps", values,
            variants=["vanilla_grpo", "no_std"],
        )
        assert "vanilla_grpo" in result
        assert "no_std" in result
        assert len(result["vanilla_grpo"]) == 4

    def test_kl_sweep(self, basic_inputs):
        log_ratios, rewards = basic_inputs
        values = [0.0, 0.01, 0.1, 1.0]
        result = sweep_parameter(
            log_ratios, rewards,
            "kl_coeff", values,
            variants=["vanilla_grpo"],
        )
        losses = result["vanilla_grpo"]
        # Higher KL coeff → higher loss (monotonic)
        for i in range(len(losses) - 1):
            assert losses[i + 1] >= losses[i] - 1e-10

    def test_beta_sweep(self, basic_inputs):
        log_ratios, rewards = basic_inputs
        values = [0.5, 1.0, 2.0]
        result = sweep_parameter(
            log_ratios, rewards,
            "beta", values,
            variants=["gspo"],
        )
        assert len(result["gspo"]) == 3

    def test_all_finite(self, basic_inputs):
        log_ratios, rewards = basic_inputs
        values = [0.1, 0.2, 0.3]
        result = sweep_parameter(
            log_ratios, rewards,
            "clip_eps", values,
        )
        for name, losses in result.items():
            for loss in losses:
                assert np.isfinite(loss), f"{name} produced non-finite loss"
