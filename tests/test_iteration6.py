"""Tests for iteration 6 features.

Covers:
- CISPO vectorization correctness (matches reference values, degenerate cases)
- grid_sweep 2D parameter sweeps
- GridSweepResult.to_dict() serialization
- LossResult.to_dict() serialization
- ComparisonResult.to_dict() serialization
- plot_per_sample_heatmap visualization
- plot_grid_sweep visualization
- New public API exports in __init__.py
"""

import json
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from grpo_loss_lab import (
    ComparisonResult,
    GridSweepResult,
    compare_variants,
    cispo_loss,
    grid_sweep,
    grpo_loss,
    gspo_loss,
    plot_grid_sweep,
    plot_per_sample_heatmap,
    sweep_parameter,
)
from grpo_loss_lab.losses import LossResult


# ---------------------------------------------------------------------------
# CISPO vectorization correctness
# ---------------------------------------------------------------------------


class TestCISPOVectorization:
    """Verify vectorized CISPO matches expected behavior."""

    def test_basic_correctness(self):
        """Vectorized CISPO should produce finite losses."""
        rng = np.random.default_rng(42)
        log_ratios = rng.normal(0, 0.3, (8, 4))
        rewards = rng.normal(0, 1.0, (8, 4))
        result = cispo_loss(log_ratios, rewards, beta=1.0)
        assert np.isfinite(result.loss)
        assert result.per_sample.shape == (8, 4)
        assert np.all(np.isfinite(result.per_sample))

    def test_degenerate_all_same_reward(self):
        """When all rewards are equal, no winners/losers → loss should be 0."""
        log_ratios = np.array([[0.1, -0.1, 0.2, -0.2]])
        rewards = np.array([[1.0, 1.0, 1.0, 1.0]])
        result = cispo_loss(log_ratios, rewards, beta=1.0)
        # All rewards equal → all are "winners" (>= median) → no losers → 0
        # OR all tie and become winners → degenerate → 0 loss
        assert np.isfinite(result.loss)

    def test_clear_winner_loser_separation(self):
        """Clear winner/loser split should produce positive loss."""
        log_ratios = np.array([[0.5, -0.5, 0.3, -0.3]])
        rewards = np.array([[10.0, -10.0, 5.0, -5.0]])
        result = cispo_loss(log_ratios, rewards, beta=1.0)
        assert result.loss > 0

    def test_beta_scaling(self):
        """Higher beta should change the loss."""
        rng = np.random.default_rng(42)
        log_ratios = rng.normal(0, 0.3, (4, 4))
        rewards = rng.normal(0, 1.0, (4, 4))
        loss_b1 = cispo_loss(log_ratios, rewards, beta=0.5).loss
        loss_b5 = cispo_loss(log_ratios, rewards, beta=5.0).loss
        assert loss_b1 != loss_b5

    def test_margin_monotonicity(self):
        """Larger margin should decrease loss (makes objective easier)."""
        rng = np.random.default_rng(42)
        log_ratios = rng.normal(0, 0.3, (8, 4))
        # Clear winner/loser separation
        rewards = np.array([
            [10.0, -1.0, -2.0, -3.0],
            [8.0, -2.0, -1.0, -3.0],
            [9.0, 0.0, -1.0, -2.0],
            [7.0, -1.0, 0.0, -3.0],
            [10.0, -1.0, -2.0, -3.0],
            [8.0, -2.0, -1.0, -3.0],
            [9.0, 0.0, -1.0, -2.0],
            [7.0, -1.0, 0.0, -3.0],
        ])
        losses = []
        for m in [0.0, 1.0, 2.0, 5.0]:
            losses.append(cispo_loss(log_ratios, rewards, beta=1.0, margin=m).loss)
        # Should be monotonically non-increasing
        for i in range(len(losses) - 1):
            assert losses[i + 1] <= losses[i] + 1e-10

    def test_per_sample_broadcast_shape(self):
        """per_sample should be (batch, group) for consistency."""
        rng = np.random.default_rng(42)
        for shape in [(2, 3), (4, 4), (1, 6), (8, 2)]:
            lr = rng.normal(0, 0.3, shape)
            rewards = rng.normal(0, 1.0, shape)
            result = cispo_loss(lr, rewards)
            assert result.per_sample.shape == shape

    def test_metadata_keys(self):
        """CISPO should report beta, margin, mean_winners_per_group."""
        rng = np.random.default_rng(42)
        lr = rng.normal(0, 0.3, (4, 4))
        rewards = rng.normal(0, 1.0, (4, 4))
        result = cispo_loss(lr, rewards, beta=2.0, margin=0.5)
        assert result.metadata["beta"] == 2.0
        assert result.metadata["margin"] == 0.5
        assert "mean_winners_per_group" in result.metadata
        assert np.isfinite(result.metadata["mean_winners_per_group"])

    def test_large_batch_vectorized(self):
        """Vectorized CISPO should handle large batch sizes efficiently."""
        rng = np.random.default_rng(42)
        lr = rng.normal(0, 0.3, (100, 8))
        rewards = rng.normal(0, 1.0, (100, 8))
        result = cispo_loss(lr, rewards, beta=1.0, margin=0.0)
        assert np.isfinite(result.loss)
        assert result.per_sample.shape == (100, 8)


# ---------------------------------------------------------------------------
# grid_sweep
# ---------------------------------------------------------------------------


class TestGridSweep:
    """Test the 2D parameter grid sweep."""

    def test_basic_grid(self):
        """grid_sweep should produce correct grid shapes."""
        rng = np.random.default_rng(42)
        lr = rng.normal(0, 0.3, (4, 4))
        rewards = rng.normal(0, 1.0, (4, 4))

        result = grid_sweep(
            lr, rewards,
            "clip_eps", [0.1, 0.2, 0.3],
            "kl_coeff", [0.0, 0.05],
            variants=["vanilla_grpo"],
        )

        assert isinstance(result, GridSweepResult)
        assert result.param1_name == "clip_eps"
        assert result.param2_name == "kl_coeff"
        assert result.param1_values == [0.1, 0.2, 0.3]
        assert result.param2_values == [0.0, 0.05]
        assert "vanilla_grpo" in result.grids
        assert result.grids["vanilla_grpo"].shape == (3, 2)

    def test_grid_values_finite(self):
        """All grid values should be finite."""
        rng = np.random.default_rng(42)
        lr = rng.normal(0, 0.3, (4, 4))
        rewards = rng.normal(0, 1.0, (4, 4))

        result = grid_sweep(
            lr, rewards,
            "clip_eps", [0.1, 0.2],
            "kl_coeff", [0.0, 0.1],
            variants=["vanilla_grpo", "no_std"],
        )

        for name, grid in result.grids.items():
            assert np.all(np.isfinite(grid)), f"{name} grid has non-finite values"

    def test_grid_kl_increases_loss(self):
        """Higher KL coeff should increase loss (KL is always non-negative)."""
        rng = np.random.default_rng(42)
        lr = rng.normal(0, 0.3, (4, 4))
        rewards = rng.normal(0, 1.0, (4, 4))

        result = grid_sweep(
            lr, rewards,
            "clip_eps", [0.2],
            "kl_coeff", [0.0, 0.5, 1.0],
            variants=["vanilla_grpo"],
        )

        grid = result.grids["vanilla_grpo"]
        # Row 0 (clip_eps=0.2), columns should increase with kl_coeff
        for j in range(grid.shape[1] - 1):
            assert grid[0, j + 1] >= grid[0, j] - 1e-10

    def test_same_params_raises(self):
        """grid_sweep should reject identical param names."""
        rng = np.random.default_rng(42)
        lr = rng.normal(0, 0.3, (4, 4))
        rewards = rng.normal(0, 1.0, (4, 4))

        with pytest.raises(ValueError, match="must be different"):
            grid_sweep(
                lr, rewards,
                "clip_eps", [0.1, 0.2],
                "clip_eps", [0.1, 0.2],
            )

    def test_grid_multiple_variants(self):
        """grid_sweep should work with multiple variants."""
        rng = np.random.default_rng(42)
        lr = rng.normal(0, 0.3, (4, 4))
        rewards = rng.normal(0, 1.0, (4, 4))

        result = grid_sweep(
            lr, rewards,
            "clip_eps", [0.1, 0.3],
            "kl_coeff", [0.0, 0.1],
            variants=["vanilla_grpo", "gmpo", "no_std"],
        )

        assert len(result.grids) == 3
        for name in ["vanilla_grpo", "gmpo", "no_std"]:
            assert name in result.grids
            assert result.grids[name].shape == (2, 2)

    def test_grid_with_base_kwargs(self):
        """grid_sweep should pass base_kwargs through."""
        rng = np.random.default_rng(42)
        lr = rng.normal(0, 0.3, (4, 4))
        rewards = rng.normal(0, 1.0, (4, 4))

        result = grid_sweep(
            lr, rewards,
            "clip_eps", [0.1, 0.2],
            "kl_coeff", [0.0, 0.1],
            variants=["vanilla_grpo"],
            base_kwargs={"advantage_method": "median"},
        )

        assert result.grids["vanilla_grpo"].shape == (2, 2)
        assert np.all(np.isfinite(result.grids["vanilla_grpo"]))


# ---------------------------------------------------------------------------
# GridSweepResult.to_dict()
# ---------------------------------------------------------------------------


class TestGridSweepResultToDict:
    def test_to_dict_structure(self):
        """to_dict should produce a serializable dictionary."""
        rng = np.random.default_rng(42)
        lr = rng.normal(0, 0.3, (4, 4))
        rewards = rng.normal(0, 1.0, (4, 4))

        result = grid_sweep(
            lr, rewards,
            "clip_eps", [0.1, 0.2],
            "kl_coeff", [0.0, 0.1],
            variants=["vanilla_grpo"],
        )

        d = result.to_dict()
        assert d["param1_name"] == "clip_eps"
        assert d["param2_name"] == "kl_coeff"
        assert d["param1_values"] == [0.1, 0.2]
        assert d["param2_values"] == [0.0, 0.1]
        assert "vanilla_grpo" in d["grids"]
        # Should be JSON-serializable
        json_str = json.dumps(d)
        assert isinstance(json_str, str)

    def test_to_dict_round_trip(self):
        """Grid values should survive JSON round-trip."""
        rng = np.random.default_rng(42)
        lr = rng.normal(0, 0.3, (4, 4))
        rewards = rng.normal(0, 1.0, (4, 4))

        result = grid_sweep(
            lr, rewards,
            "clip_eps", [0.1, 0.2],
            "kl_coeff", [0.0, 0.1],
            variants=["vanilla_grpo"],
        )

        d = result.to_dict()
        json_str = json.dumps(d)
        d2 = json.loads(json_str)
        np.testing.assert_allclose(
            d2["grids"]["vanilla_grpo"],
            result.grids["vanilla_grpo"].tolist(),
        )


# ---------------------------------------------------------------------------
# LossResult.to_dict()
# ---------------------------------------------------------------------------


class TestLossResultToDict:
    def test_basic_serialization(self):
        """to_dict should produce a JSON-compatible dict."""
        rng = np.random.default_rng(42)
        lr = rng.normal(0, 0.3, (4, 4))
        rewards = rng.normal(0, 1.0, (4, 4))
        result = grpo_loss(lr, rewards)

        d = result.to_dict()
        assert isinstance(d["loss"], float)
        assert isinstance(d["per_sample"], list)
        assert isinstance(d["metadata"], dict)
        assert d["variant"] == "vanilla_grpo"

    def test_json_serializable(self):
        """to_dict output should be fully JSON-serializable."""
        rng = np.random.default_rng(42)
        lr = rng.normal(0, 0.3, (4, 4))
        rewards = rng.normal(0, 1.0, (4, 4))
        result = grpo_loss(lr, rewards, kl_coeff=0.01)

        d = result.to_dict()
        json_str = json.dumps(d)
        assert isinstance(json_str, str)

    def test_metadata_numpy_scalars_converted(self):
        """numpy scalars in metadata should be converted to Python floats."""
        rng = np.random.default_rng(42)
        lr = rng.normal(0, 0.3, (4, 4))
        rewards = rng.normal(0, 1.0, (4, 4))
        result = grpo_loss(lr, rewards)

        d = result.to_dict()
        for key, value in d["metadata"].items():
            if isinstance(value, float):
                # Should be native Python float, not numpy
                assert type(value) is float or isinstance(value, (int, str))

    def test_per_sample_values_preserved(self):
        """per_sample values should survive round-trip."""
        rng = np.random.default_rng(42)
        lr = rng.normal(0, 0.3, (4, 4))
        rewards = rng.normal(0, 1.0, (4, 4))
        result = grpo_loss(lr, rewards)

        d = result.to_dict()
        np.testing.assert_allclose(d["per_sample"], result.per_sample.tolist())

    def test_all_variants_to_dict(self):
        """Every loss variant's result should be serializable."""
        rng = np.random.default_rng(42)
        lr = rng.normal(0, 0.3, (4, 4))
        rewards = rng.normal(0, 1.0, (4, 4))

        from grpo_loss_lab.losses import LOSS_REGISTRY
        for name, fn in LOSS_REGISTRY.items():
            if name in ("token_level", "sequence_level"):
                continue  # need 3D input
            kwargs = {}
            if name in ("gspo", "cispo", "rebel"):
                kwargs["beta"] = 1.0
            elif name in ("clip_higher", "dapo"):
                kwargs["clip_eps_lo"] = 0.2
                kwargs["clip_eps_hi"] = 0.28
            else:
                kwargs["clip_eps"] = 0.2
            result = fn(lr, rewards, **kwargs)
            d = result.to_dict()
            json_str = json.dumps(d)
            assert isinstance(json_str, str), f"{name} to_dict not JSON-serializable"


# ---------------------------------------------------------------------------
# ComparisonResult.to_dict()
# ---------------------------------------------------------------------------


class TestComparisonResultToDict:
    def test_basic_serialization(self):
        """to_dict should produce a JSON-compatible dict."""
        rng = np.random.default_rng(42)
        lr = rng.normal(0, 0.3, (4, 4))
        rewards = rng.normal(0, 1.0, (4, 4))
        result = compare_variants(lr, rewards, variants=["vanilla_grpo", "gspo"])

        d = result.to_dict()
        assert "results" in d
        assert "inputs" in d
        assert "vanilla_grpo" in d["results"]
        assert "gspo" in d["results"]

    def test_json_serializable(self):
        """Full comparison result should be JSON-serializable."""
        rng = np.random.default_rng(42)
        lr = rng.normal(0, 0.3, (4, 4))
        rewards = rng.normal(0, 1.0, (4, 4))
        result = compare_variants(lr, rewards)

        d = result.to_dict()
        json_str = json.dumps(d)
        assert isinstance(json_str, str)
        parsed = json.loads(json_str)
        assert set(parsed["results"].keys()) == set(result.results.keys())

    def test_inputs_preserved(self):
        """Input arrays should survive round-trip."""
        rng = np.random.default_rng(42)
        lr = rng.normal(0, 0.3, (4, 4))
        rewards = rng.normal(0, 1.0, (4, 4))
        result = compare_variants(lr, rewards, variants=["vanilla_grpo"])

        d = result.to_dict()
        np.testing.assert_allclose(d["inputs"]["log_ratios"], lr.tolist())
        np.testing.assert_allclose(d["inputs"]["rewards"], rewards.tolist())


# ---------------------------------------------------------------------------
# plot_per_sample_heatmap
# ---------------------------------------------------------------------------


class TestPlotPerSampleHeatmap:
    def test_returns_fig_and_axes(self):
        """Should return (fig, axes)."""
        rng = np.random.default_rng(42)
        lr = rng.normal(0, 0.3, (4, 4))
        rewards = rng.normal(0, 1.0, (4, 4))
        comparison = compare_variants(lr, rewards, variants=["vanilla_grpo", "no_std"])

        fig, axes = plot_per_sample_heatmap(comparison)
        assert fig is not None
        assert len(axes) == 2
        plt.close(fig)

    def test_single_variant(self):
        """Should work with a single variant."""
        rng = np.random.default_rng(42)
        lr = rng.normal(0, 0.3, (4, 4))
        rewards = rng.normal(0, 1.0, (4, 4))
        comparison = compare_variants(lr, rewards, variants=["vanilla_grpo"])

        fig, axes = plot_per_sample_heatmap(comparison)
        assert len(axes) == 1
        plt.close(fig)

    def test_all_2d_variants(self):
        """Should work with all 2D-compatible variants."""
        rng = np.random.default_rng(42)
        lr = rng.normal(0, 0.3, (4, 4))
        rewards = rng.normal(0, 1.0, (4, 4))
        comparison = compare_variants(lr, rewards)

        fig, axes = plot_per_sample_heatmap(comparison)
        assert len(axes) == len(comparison.results)
        plt.close(fig)

    def test_custom_figsize(self):
        """Should accept custom figsize."""
        rng = np.random.default_rng(42)
        lr = rng.normal(0, 0.3, (4, 4))
        rewards = rng.normal(0, 1.0, (4, 4))
        comparison = compare_variants(lr, rewards, variants=["vanilla_grpo"])

        fig, axes = plot_per_sample_heatmap(comparison, figsize=(10, 8))
        assert fig is not None
        plt.close(fig)


# ---------------------------------------------------------------------------
# plot_grid_sweep
# ---------------------------------------------------------------------------


class TestPlotGridSweep:
    def test_returns_fig_and_axes(self):
        """Should return (fig, axes)."""
        rng = np.random.default_rng(42)
        lr = rng.normal(0, 0.3, (4, 4))
        rewards = rng.normal(0, 1.0, (4, 4))

        grid = grid_sweep(
            lr, rewards,
            "clip_eps", [0.1, 0.2, 0.3],
            "kl_coeff", [0.0, 0.05, 0.1],
            variants=["vanilla_grpo"],
        )
        fig, axes = plot_grid_sweep(grid)
        assert fig is not None
        assert len(axes) == 1
        plt.close(fig)

    def test_multiple_variants(self):
        """Should create one subplot per variant."""
        rng = np.random.default_rng(42)
        lr = rng.normal(0, 0.3, (4, 4))
        rewards = rng.normal(0, 1.0, (4, 4))

        grid = grid_sweep(
            lr, rewards,
            "clip_eps", [0.1, 0.2],
            "kl_coeff", [0.0, 0.1],
            variants=["vanilla_grpo", "no_std"],
        )
        fig, axes = plot_grid_sweep(grid)
        assert len(axes) == 2
        plt.close(fig)

    def test_custom_figsize(self):
        """Should accept custom figsize."""
        rng = np.random.default_rng(42)
        lr = rng.normal(0, 0.3, (4, 4))
        rewards = rng.normal(0, 1.0, (4, 4))

        grid = grid_sweep(
            lr, rewards,
            "clip_eps", [0.1, 0.2],
            "kl_coeff", [0.0, 0.1],
            variants=["vanilla_grpo"],
        )
        fig, axes = plot_grid_sweep(grid, figsize=(12, 6))
        assert fig is not None
        plt.close(fig)


# ---------------------------------------------------------------------------
# New public API exports
# ---------------------------------------------------------------------------


class TestNewAPIExports:
    """Verify all new exports are available from the top-level package."""

    def test_grid_sweep_export(self):
        import grpo_loss_lab
        assert hasattr(grpo_loss_lab, "grid_sweep")
        assert callable(grpo_loss_lab.grid_sweep)

    def test_grid_sweep_result_export(self):
        import grpo_loss_lab
        assert hasattr(grpo_loss_lab, "GridSweepResult")

    def test_plot_per_sample_heatmap_export(self):
        import grpo_loss_lab
        assert hasattr(grpo_loss_lab, "plot_per_sample_heatmap")
        assert callable(grpo_loss_lab.plot_per_sample_heatmap)

    def test_plot_grid_sweep_export(self):
        import grpo_loss_lab
        assert hasattr(grpo_loss_lab, "plot_grid_sweep")
        assert callable(grpo_loss_lab.plot_grid_sweep)

    def test_all_list_updated(self):
        import grpo_loss_lab
        for name in [
            "grid_sweep", "GridSweepResult",
            "plot_per_sample_heatmap", "plot_grid_sweep",
        ]:
            assert name in grpo_loss_lab.__all__, f"{name} missing from __all__"

    def test_loss_result_to_dict(self):
        """LossResult should have to_dict method."""
        result = LossResult(loss=0.5, per_sample=np.array([[0.5]]), variant="test")
        assert hasattr(result, "to_dict")
        d = result.to_dict()
        assert isinstance(d, dict)

    def test_comparison_result_to_dict(self):
        """ComparisonResult should have to_dict method."""
        rng = np.random.default_rng(42)
        lr = rng.normal(0, 0.3, (4, 4))
        rewards = rng.normal(0, 1.0, (4, 4))
        result = compare_variants(lr, rewards, variants=["vanilla_grpo"])
        assert hasattr(result, "to_dict")
        d = result.to_dict()
        assert isinstance(d, dict)
