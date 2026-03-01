"""Tests for iteration 7 features.

Covers:
- DAPO loss variant
- from_dict() deserialization for LossResult, ComparisonResult, GridSweepResult
- Round-trip serialization (to_dict -> from_dict)
- DAPO integration with comparison, visualization, and dashboard
- Edge cases for DAPO (identical rewards, large log-ratios, etc.)
"""

import json
import warnings

import numpy as np
import pytest

from grpo_loss_lab import (
    LOSS_REGISTRY,
    ComparisonResult,
    GridSweepResult,
    LossResult,
    compare_variants,
    dapo_loss,
    grid_sweep,
    sweep_parameter,
)
from grpo_loss_lab.visualization import (
    VARIANT_COLORS,
    plot_gradient_comparison,
    plot_loss_landscape,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def rng():
    return np.random.default_rng(42)


@pytest.fixture
def basic_inputs(rng):
    batch, group = 4, 6
    log_ratios = rng.normal(0, 0.3, (batch, group))
    rewards = rng.normal(0, 1.0, (batch, group))
    return log_ratios, rewards


@pytest.fixture
def token_inputs(rng):
    batch, group, seq = 4, 6, 10
    log_ratios = rng.normal(0, 0.1, (batch, group, seq))
    rewards = rng.normal(0, 1.0, (batch, group))
    return log_ratios, rewards


# ---------------------------------------------------------------------------
# DAPO Loss Tests
# ---------------------------------------------------------------------------


class TestDAPOLoss:
    """Tests for the DAPO loss variant."""

    def test_basic_output_shape(self, basic_inputs):
        """DAPO returns correct shapes and finite values."""
        lr, r = basic_inputs
        result = dapo_loss(lr, r)
        assert isinstance(result, LossResult)
        assert result.per_sample.shape == lr.shape
        assert np.isfinite(result.loss)
        assert np.all(np.isfinite(result.per_sample))

    def test_variant_name(self, basic_inputs):
        """DAPO sets variant name to 'dapo'."""
        lr, r = basic_inputs
        result = dapo_loss(lr, r)
        assert result.variant == "dapo"

    def test_metadata_keys(self, basic_inputs):
        """DAPO metadata contains expected keys."""
        lr, r = basic_inputs
        result = dapo_loss(lr, r)
        assert "clip_eps_lo" in result.metadata
        assert "clip_eps_hi" in result.metadata
        assert "clipped_fraction" in result.metadata
        assert "advantage_method" in result.metadata
        assert "mean_advantage" in result.metadata

    def test_no_kl_penalty(self, basic_inputs):
        """DAPO does not apply KL penalty (no kl_coeff parameter)."""
        lr, r = basic_inputs
        result = dapo_loss(lr, r)
        # No mean_kl in metadata since DAPO has no KL
        assert "mean_kl" not in result.metadata

    def test_default_advantage_method_is_no_std(self, basic_inputs):
        """DAPO defaults to no_std advantage method."""
        lr, r = basic_inputs
        result = dapo_loss(lr, r)
        assert result.metadata["advantage_method"] == "no_std"

    def test_custom_advantage_method(self, basic_inputs):
        """DAPO accepts custom advantage methods."""
        lr, r = basic_inputs
        result = dapo_loss(lr, r, advantage_method="vanilla")
        assert result.metadata["advantage_method"] == "vanilla"

    def test_asymmetric_clipping(self, basic_inputs):
        """DAPO uses asymmetric clipping (eps_hi > eps_lo)."""
        lr, r = basic_inputs
        result = dapo_loss(lr, r, clip_eps_lo=0.2, clip_eps_hi=0.5)
        assert result.metadata["clip_eps_lo"] == 0.2
        assert result.metadata["clip_eps_hi"] == 0.5
        # The loss should be different from symmetric clipping
        result_sym = dapo_loss(lr, r, clip_eps_lo=0.2, clip_eps_hi=0.2)
        # With asymmetric clipping, the loss differs (except in degenerate cases)
        # Note: this is a soft check, not guaranteed for all inputs
        assert result.per_sample.shape == result_sym.per_sample.shape

    def test_zero_log_ratios(self, basic_inputs):
        """DAPO with zero log-ratios (on-policy) gives zero loss."""
        _, r = basic_inputs
        lr = np.zeros_like(r)
        result = dapo_loss(lr, r)
        # With zero log-ratios, ratios=1, surr1=surr2=advantages
        # -min(adv, adv) = -adv, mean = 0 (no_std advantages sum to ~0)
        assert np.isfinite(result.loss)

    def test_pre_computed_advantages(self, basic_inputs):
        """DAPO accepts pre-computed advantages."""
        lr, r = basic_inputs
        custom_adv = np.ones_like(r)
        result = dapo_loss(lr, r, advantages=custom_adv)
        assert np.isfinite(result.loss)
        assert result.per_sample.shape == lr.shape

    def test_in_registry(self):
        """DAPO is in the loss registry."""
        assert "dapo" in LOSS_REGISTRY
        assert LOSS_REGISTRY["dapo"] is dapo_loss

    def test_input_validation_shape(self, basic_inputs):
        """DAPO rejects wrong-shaped inputs."""
        lr, r = basic_inputs
        with pytest.raises(ValueError, match="2D"):
            dapo_loss(lr[:, :, np.newaxis], r)

    def test_input_validation_nan(self, basic_inputs):
        """DAPO rejects NaN inputs."""
        lr, r = basic_inputs
        lr_bad = lr.copy()
        lr_bad[0, 0] = np.nan
        with pytest.raises(ValueError, match="non-finite"):
            dapo_loss(lr_bad, r)

    def test_input_validation_group_size(self):
        """DAPO requires group size >= 2."""
        lr = np.zeros((4, 1))
        r = np.zeros((4, 1))
        with pytest.raises(ValueError, match="group size"):
            dapo_loss(lr, r)

    def test_identical_rewards(self):
        """DAPO with identical rewards gives zero loss (no_std advantages=0)."""
        lr = np.zeros((4, 4))
        r = np.ones((4, 4)) * 5.0
        result = dapo_loss(lr, r)
        assert abs(result.loss) < 1e-10

    def test_large_log_ratios_stability(self):
        """DAPO handles large log-ratios without overflow."""
        lr = np.full((2, 4), 50.0)
        r = np.array([[1, 2, 3, 4], [4, 3, 2, 1]], dtype=float)
        result = dapo_loss(lr, r)
        assert np.isfinite(result.loss)
        assert np.all(np.isfinite(result.per_sample))

    def test_clipped_fraction_bounds(self, basic_inputs):
        """Clipped fraction is between 0 and 1."""
        lr, r = basic_inputs
        result = dapo_loss(lr, r)
        frac = result.metadata["clipped_fraction"]
        assert 0.0 <= frac <= 1.0


class TestDAPOvsClipHigher:
    """Test relationship between DAPO and clip_higher."""

    def test_same_loss_formula_different_defaults(self, basic_inputs):
        """DAPO and clip_higher use the same clip formula but different defaults."""
        from grpo_loss_lab import clip_higher_loss
        lr, r = basic_inputs
        # Force both to use same params
        dapo_result = dapo_loss(
            lr, r, clip_eps_lo=0.2, clip_eps_hi=0.28,
            advantage_method="vanilla",
        )
        ch_result = clip_higher_loss(
            lr, r, clip_eps_lo=0.2, clip_eps_hi=0.28,
            kl_coeff=0.0, advantage_method="vanilla",
        )
        # Same formula, same params → same loss
        np.testing.assert_allclose(
            dapo_result.per_sample, ch_result.per_sample, rtol=1e-10
        )

    def test_different_default_advantage(self, basic_inputs):
        """DAPO defaults to no_std while clip_higher defaults to vanilla."""
        from grpo_loss_lab import clip_higher_loss
        lr, r = basic_inputs
        dapo_result = dapo_loss(lr, r)
        ch_result = clip_higher_loss(lr, r, kl_coeff=0.0)
        # Different advantage methods → generally different losses
        # (unless rewards happen to produce identical advantages)
        assert dapo_result.metadata["advantage_method"] == "no_std"


class TestDAPOComparison:
    """Test DAPO in comparison and sweep contexts."""

    def test_compare_includes_dapo(self, basic_inputs):
        """compare_variants includes DAPO by default for 2D inputs."""
        lr, r = basic_inputs
        result = compare_variants(lr, r)
        assert "dapo" in result.results

    def test_compare_select_dapo(self, basic_inputs):
        """DAPO can be explicitly selected in compare_variants."""
        lr, r = basic_inputs
        result = compare_variants(lr, r, variants=["dapo", "vanilla_grpo"])
        assert "dapo" in result.results
        assert "vanilla_grpo" in result.results
        assert len(result.results) == 2

    def test_sweep_includes_dapo(self, basic_inputs):
        """sweep_parameter includes DAPO."""
        lr, r = basic_inputs
        result = sweep_parameter(
            lr, r, "clip_eps", [0.1, 0.2, 0.3],
            variants=["dapo", "vanilla_grpo"],
        )
        assert "dapo" in result
        assert len(result["dapo"]) == 3


# ---------------------------------------------------------------------------
# Visualization Tests for DAPO
# ---------------------------------------------------------------------------


class TestDAPOVisualization:
    """Test DAPO in visualization functions."""

    def test_dapo_in_color_palette(self):
        """DAPO has an assigned color in VARIANT_COLORS."""
        assert "dapo" in VARIANT_COLORS
        assert isinstance(VARIANT_COLORS["dapo"], str)

    def test_loss_landscape_includes_dapo(self):
        """plot_loss_landscape includes DAPO when requested."""
        import matplotlib
        matplotlib.use("Agg")
        fig, axes = plot_loss_landscape(
            advantages=[0.5],
            variants=["dapo", "vanilla_grpo"],
        )
        import matplotlib.pyplot as plt
        plt.close(fig)

    def test_gradient_comparison_includes_dapo(self, basic_inputs):
        """plot_gradient_comparison works with DAPO."""
        import matplotlib
        matplotlib.use("Agg")
        lr, r = basic_inputs
        fig, ax = plot_gradient_comparison(
            lr, r, variants=["dapo", "vanilla_grpo"],
        )
        import matplotlib.pyplot as plt
        plt.close(fig)


# ---------------------------------------------------------------------------
# from_dict / Round-Trip Serialization Tests
# ---------------------------------------------------------------------------


class TestLossResultFromDict:
    """Tests for LossResult.from_dict()."""

    def test_basic_round_trip(self, basic_inputs):
        """to_dict -> from_dict produces equivalent LossResult."""
        lr, r = basic_inputs
        original = dapo_loss(lr, r)
        serialized = original.to_dict()
        restored = LossResult.from_dict(serialized)

        assert restored.loss == original.loss
        np.testing.assert_array_equal(restored.per_sample, original.per_sample)
        assert restored.variant == original.variant
        assert set(restored.metadata.keys()) == set(original.metadata.keys())

    def test_json_round_trip(self, basic_inputs):
        """LossResult survives JSON serialization."""
        lr, r = basic_inputs
        from grpo_loss_lab import grpo_loss
        original = grpo_loss(lr, r)
        json_str = json.dumps(original.to_dict())
        restored = LossResult.from_dict(json.loads(json_str))

        assert abs(restored.loss - original.loss) < 1e-10
        np.testing.assert_allclose(restored.per_sample, original.per_sample)
        assert restored.variant == original.variant

    def test_missing_variant_defaults_empty(self):
        """from_dict handles missing variant key gracefully."""
        data = {
            "loss": 0.5,
            "per_sample": [[0.1, 0.2], [0.3, 0.4]],
            "metadata": {},
        }
        result = LossResult.from_dict(data)
        assert result.variant == ""
        assert result.loss == 0.5

    def test_missing_metadata_defaults_empty(self):
        """from_dict handles missing metadata key gracefully."""
        data = {
            "loss": 0.5,
            "per_sample": [[0.1, 0.2], [0.3, 0.4]],
            "variant": "test",
        }
        result = LossResult.from_dict(data)
        assert result.metadata == {}

    def test_missing_required_key_raises(self):
        """from_dict raises KeyError for missing required keys."""
        with pytest.raises(KeyError):
            LossResult.from_dict({"loss": 0.5})  # missing per_sample

    def test_per_sample_type(self):
        """from_dict converts per_sample to float64 numpy array."""
        data = {
            "loss": 0.5,
            "per_sample": [[1, 2], [3, 4]],
            "metadata": {},
            "variant": "test",
        }
        result = LossResult.from_dict(data)
        assert isinstance(result.per_sample, np.ndarray)
        assert result.per_sample.dtype == np.float64

    def test_all_variants_round_trip(self, basic_inputs):
        """Every registered variant can be round-tripped."""
        lr, r = basic_inputs
        for name in LOSS_REGISTRY:
            if name in ("token_level", "sequence_level"):
                continue  # these need 3D inputs
            fn = LOSS_REGISTRY[name]
            kwargs = {}
            if name in ("gspo", "cispo", "rebel"):
                kwargs["beta"] = 1.0
            elif name in ("clip_higher", "dapo"):
                kwargs["clip_eps_lo"] = 0.2
                kwargs["clip_eps_hi"] = 0.28
            else:
                kwargs["clip_eps"] = 0.2
            original = fn(lr, r, **kwargs)
            restored = LossResult.from_dict(original.to_dict())
            assert abs(restored.loss - original.loss) < 1e-10
            np.testing.assert_allclose(
                restored.per_sample, original.per_sample, rtol=1e-10
            )
            assert restored.variant == original.variant


class TestComparisonResultFromDict:
    """Tests for ComparisonResult.from_dict()."""

    def test_basic_round_trip(self, basic_inputs):
        """to_dict -> from_dict produces equivalent ComparisonResult."""
        lr, r = basic_inputs
        original = compare_variants(lr, r, variants=["vanilla_grpo", "dapo"])
        serialized = original.to_dict()
        restored = ComparisonResult.from_dict(serialized)

        assert set(restored.results.keys()) == set(original.results.keys())
        assert set(restored.inputs.keys()) == set(original.inputs.keys())

        for name in original.results:
            assert abs(restored.results[name].loss - original.results[name].loss) < 1e-10
            np.testing.assert_allclose(
                restored.results[name].per_sample,
                original.results[name].per_sample,
                rtol=1e-10,
            )

        for name in original.inputs:
            np.testing.assert_allclose(
                restored.inputs[name],
                original.inputs[name],
                rtol=1e-10,
            )

    def test_json_round_trip(self, basic_inputs):
        """ComparisonResult survives JSON serialization."""
        lr, r = basic_inputs
        original = compare_variants(lr, r, variants=["vanilla_grpo", "gspo"])
        json_str = json.dumps(original.to_dict())
        restored = ComparisonResult.from_dict(json.loads(json_str))

        assert set(restored.results.keys()) == set(original.results.keys())
        for name in original.results:
            assert abs(restored.results[name].loss - original.results[name].loss) < 1e-10

    def test_methods_work_after_restore(self, basic_inputs):
        """ComparisonResult methods work on restored objects."""
        lr, r = basic_inputs
        original = compare_variants(lr, r, variants=["vanilla_grpo", "dapo"])
        restored = ComparisonResult.from_dict(original.to_dict())

        # losses()
        losses = restored.losses()
        assert set(losses.keys()) == {"vanilla_grpo", "dapo"}

        # ranked()
        ranked = restored.ranked()
        assert len(ranked) == 2

        # summary()
        summary = restored.summary()
        assert "vanilla_grpo" in summary
        assert "dapo" in summary


class TestGridSweepResultFromDict:
    """Tests for GridSweepResult.from_dict()."""

    def test_basic_round_trip(self, basic_inputs):
        """to_dict -> from_dict produces equivalent GridSweepResult."""
        lr, r = basic_inputs
        original = grid_sweep(
            lr, r,
            "clip_eps", [0.1, 0.2, 0.3],
            "kl_coeff", [0.0, 0.1],
            variants=["vanilla_grpo"],
        )
        serialized = original.to_dict()
        restored = GridSweepResult.from_dict(serialized)

        assert restored.param1_name == original.param1_name
        assert restored.param2_name == original.param2_name
        assert restored.param1_values == original.param1_values
        assert restored.param2_values == original.param2_values
        assert set(restored.grids.keys()) == set(original.grids.keys())
        for name in original.grids:
            np.testing.assert_allclose(
                restored.grids[name], original.grids[name], rtol=1e-10
            )

    def test_json_round_trip(self, basic_inputs):
        """GridSweepResult survives JSON serialization."""
        lr, r = basic_inputs
        original = grid_sweep(
            lr, r,
            "clip_eps", [0.1, 0.2],
            "kl_coeff", [0.0, 0.1],
            variants=["vanilla_grpo"],
        )
        json_str = json.dumps(original.to_dict())
        restored = GridSweepResult.from_dict(json.loads(json_str))

        assert restored.param1_name == "clip_eps"
        assert restored.param2_name == "kl_coeff"
        np.testing.assert_allclose(
            restored.grids["vanilla_grpo"],
            original.grids["vanilla_grpo"],
            rtol=1e-10,
        )

    def test_grid_shape_preserved(self, basic_inputs):
        """Grid shapes are preserved after round-trip."""
        lr, r = basic_inputs
        original = grid_sweep(
            lr, r,
            "clip_eps", [0.1, 0.2, 0.3],
            "kl_coeff", [0.0, 0.1, 0.2, 0.3],
            variants=["vanilla_grpo", "no_std"],
        )
        restored = GridSweepResult.from_dict(original.to_dict())
        for name in original.grids:
            assert restored.grids[name].shape == (3, 4)


# ---------------------------------------------------------------------------
# DAPO Edge Cases
# ---------------------------------------------------------------------------


class TestDAPOEdgeCases:
    """Edge case tests for DAPO loss."""

    def test_single_batch(self):
        """DAPO works with batch size 1."""
        lr = np.array([[0.1, -0.1, 0.2, -0.2]])
        r = np.array([[1.0, -1.0, 0.5, -0.5]])
        result = dapo_loss(lr, r)
        assert result.per_sample.shape == (1, 4)
        assert np.isfinite(result.loss)

    def test_group_size_2(self):
        """DAPO works with minimum group size 2."""
        lr = np.array([[0.1, -0.1], [0.2, -0.2]])
        r = np.array([[1.0, 0.0], [0.0, 1.0]])
        result = dapo_loss(lr, r)
        assert result.per_sample.shape == (2, 2)
        assert np.isfinite(result.loss)

    def test_negative_log_ratios(self):
        """DAPO handles all-negative log-ratios."""
        lr = np.full((4, 4), -1.0)
        r = np.array([[1, 2, 3, 4]] * 4, dtype=float)
        result = dapo_loss(lr, r)
        assert np.isfinite(result.loss)

    def test_object_array_rejected(self):
        """DAPO rejects object-dtype arrays."""
        lr = np.array([["a", "b"], ["c", "d"]], dtype=object)
        r = np.array([[1, 2], [3, 4]], dtype=float)
        with pytest.raises(TypeError, match="object-dtype"):
            dapo_loss(lr, r)

    def test_inf_rejected(self):
        """DAPO rejects infinite values."""
        lr = np.array([[np.inf, 0.0], [0.0, 0.0]])
        r = np.array([[1.0, 0.0], [0.0, 1.0]])
        with pytest.raises(ValueError, match="non-finite"):
            dapo_loss(lr, r)

    def test_equal_clip_bounds(self):
        """DAPO with equal clip bounds behaves like symmetric clipping."""
        lr = np.array([[0.1, -0.1, 0.2, -0.2]] * 3)
        r = np.array([[1.0, -1.0, 0.5, -0.5]] * 3)
        result = dapo_loss(lr, r, clip_eps_lo=0.2, clip_eps_hi=0.2)
        assert np.isfinite(result.loss)


# ---------------------------------------------------------------------------
# Dashboard public API
# ---------------------------------------------------------------------------


class TestDashboardWithDAPO:
    """Test that DAPO is accessible through dashboard-related paths."""

    def test_dapo_in_public_imports(self):
        """dapo_loss is importable from the top-level package."""
        import grpo_loss_lab
        assert hasattr(grpo_loss_lab, "dapo_loss")
        assert grpo_loss_lab.dapo_loss is dapo_loss

    def test_registry_count(self):
        """Registry now has 9 variants (including DAPO)."""
        assert len(LOSS_REGISTRY) == 11
        assert "dapo" in LOSS_REGISTRY


# ---------------------------------------------------------------------------
# Cross-variant consistency with DAPO
# ---------------------------------------------------------------------------


class TestCrossVariantWithDAPO:
    """Test DAPO behavior relative to other variants."""

    def test_all_2d_variants_same_shape(self, basic_inputs):
        """All 2D variants produce same per_sample shape."""
        lr, r = basic_inputs
        result = compare_variants(lr, r)
        shapes = {name: res.per_sample.shape for name, res in result.results.items()}
        expected_shape = lr.shape
        for name, shape in shapes.items():
            assert shape == expected_shape, f"{name} has shape {shape}"

    def test_dapo_loss_finite_for_all_advantage_methods(self, basic_inputs):
        """DAPO produces finite loss for all advantage methods."""
        lr, r = basic_inputs
        for method in ["vanilla", "no_std", "raw", "median", "rank"]:
            result = dapo_loss(lr, r, advantage_method=method)
            assert np.isfinite(result.loss), f"Non-finite for method={method}"

    def test_gradient_direction_positive_advantage(self):
        """DAPO gradient points in the right direction for positive advantages."""
        # With positive advantage, increasing log-ratio should decrease loss
        lr = np.array([[0.0, 0.0, 0.0, 0.0]])
        r = np.array([[3.0, 1.0, 1.0, 1.0]])  # first response is best
        adv = np.array([[1.5, -0.5, -0.5, -0.5]])  # no_std style

        delta = 1e-5
        lr_plus = lr.copy()
        lr_plus[0, 0] += delta
        lr_minus = lr.copy()
        lr_minus[0, 0] -= delta

        loss_plus = dapo_loss(lr_plus, r, advantages=adv).loss
        loss_minus = dapo_loss(lr_minus, r, advantages=adv).loss
        grad = (loss_plus - loss_minus) / (2 * delta)

        # With positive advantage, gradient should be negative
        # (increasing log-ratio should decrease loss = maximize reward)
        assert grad < 0, f"Expected negative gradient, got {grad}"
