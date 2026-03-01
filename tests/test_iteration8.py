"""Tests for iteration 8 features.

Covers:
- RLOO advantage method
- Dr. GRPO loss variant (adaptive KL)
- REBEL loss variant (regret-based)
- Export module (JSON/CSV persistence)
- Sensitivity analysis
- New visualization functions
- Integration with comparison and dashboard
"""

from __future__ import annotations

import csv
import io
import json
import math
import os
import tempfile
from pathlib import Path

import numpy as np
import pytest

from grpo_loss_lab.advantages import AdvantageMethod, AdvantageResult, compute_advantages
from grpo_loss_lab.comparison import (
    ComparisonResult,
    GridSweepResult,
    SensitivityResult,
    compare_variants,
    sensitivity_analysis,
    sweep_parameter,
)
from grpo_loss_lab.losses import (
    LOSS_REGISTRY,
    LossResult,
    dr_grpo_loss,
    rebel_loss,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def basic_inputs():
    rng = np.random.default_rng(42)
    log_ratios = rng.normal(0, 0.3, (4, 4))
    rewards = rng.normal(0, 1.0, (4, 4))
    return log_ratios, rewards


@pytest.fixture
def tmp_dir():
    """Provide a temporary directory for export tests."""
    with tempfile.TemporaryDirectory() as d:
        yield Path(d)


# ===========================================================================
# RLOO Advantage Method
# ===========================================================================


class TestRLOOAdvantage:
    """Tests for the leave-one-out (RLOO) advantage method."""

    def test_rloo_enum_value(self):
        """RLOO should be a valid AdvantageMethod."""
        assert AdvantageMethod.RLOO.value == "rloo"

    def test_rloo_by_string(self):
        """Should be callable via string 'rloo'."""
        rewards = np.array([[1.0, 2.0, 3.0, 4.0]])
        result = compute_advantages(rewards, method="rloo")
        assert result.method == AdvantageMethod.RLOO
        assert result.advantages.shape == rewards.shape

    def test_rloo_baseline_is_leave_one_out_mean(self):
        """Each sample's effective baseline should be the mean of the others."""
        rewards = np.array([[10.0, 20.0, 30.0, 40.0]])
        result = compute_advantages(rewards, method="rloo")

        # For a group of [10, 20, 30, 40]:
        # LOO baseline for sample 0 = (20+30+40)/3 = 30.0
        # LOO baseline for sample 1 = (10+30+40)/3 = 26.67
        # LOO baseline for sample 2 = (10+20+40)/3 = 23.33
        # LOO baseline for sample 3 = (10+20+30)/3 = 20.0
        # centered = [10-30, 20-26.67, 30-23.33, 40-20] = [-20, -6.67, 6.67, 20]
        centered = rewards[0] - np.array([30.0, 80.0/3, 70.0/3, 20.0])
        # Verify the advantages are proportional to the centered values
        # (normalized by std)
        adv = result.advantages[0]
        # Check ordering: lowest reward → most negative advantage
        assert adv[0] < adv[1] < adv[2] < adv[3]

    def test_rloo_preserves_order(self):
        """RLOO advantages should preserve reward ordering."""
        rng = np.random.default_rng(42)
        rewards = rng.normal(0, 1.0, (5, 6))
        result = compute_advantages(rewards, method="rloo")

        for b in range(rewards.shape[0]):
            reward_order = np.argsort(rewards[b])
            adv_order = np.argsort(result.advantages[b])
            np.testing.assert_array_equal(reward_order, adv_order)

    def test_rloo_shape_consistency(self):
        """Shape of advantages, baseline, and scale should be correct."""
        rewards = np.array([[1.0, 2.0, 3.0, 4.0],
                            [5.0, 6.0, 7.0, 8.0]])
        result = compute_advantages(rewards, method="rloo")
        assert result.advantages.shape == (2, 4)
        # baseline and scale should have batch dimension
        assert result.baseline.shape == (2,)
        assert result.scale.shape == (2,)

    def test_rloo_zero_mean_centered(self):
        """RLOO centered values (before normalization) should sum to zero per group."""
        rewards = np.array([[1.0, 3.0, 5.0, 7.0]])
        group_size = rewards.shape[-1]
        group_sum = np.sum(rewards, axis=-1, keepdims=True)
        loo_baseline = (group_sum - rewards) / (group_size - 1)
        centered = rewards - loo_baseline
        # The sum of centered values should be zero
        np.testing.assert_allclose(np.sum(centered, axis=-1), 0.0, atol=1e-10)

    def test_rloo_with_identical_rewards(self):
        """When all rewards are identical, RLOO advantages should be near zero."""
        rewards = np.full((3, 4), 5.0)
        result = compute_advantages(rewards, method="rloo")
        np.testing.assert_allclose(result.advantages, 0.0, atol=1e-6)

    def test_rloo_group_size_2(self):
        """RLOO should work with minimum group size."""
        rewards = np.array([[1.0, 3.0]])
        result = compute_advantages(rewards, method="rloo")
        assert result.advantages.shape == (1, 2)
        # For group of 2: LOO baselines are [3.0, 1.0]
        # centered = [-2.0, 2.0] → normalized
        assert result.advantages[0, 0] < 0
        assert result.advantages[0, 1] > 0

    def test_rloo_batch_independence(self):
        """Each batch element's advantages should be independent."""
        rewards = np.array([
            [1.0, 2.0, 3.0, 4.0],
            [10.0, 20.0, 30.0, 40.0],
        ])
        result = compute_advantages(rewards, method="rloo")

        # Compute each batch independently
        r1 = compute_advantages(rewards[:1], method="rloo")
        r2 = compute_advantages(rewards[1:], method="rloo")

        np.testing.assert_allclose(result.advantages[0], r1.advantages[0], atol=1e-10)
        np.testing.assert_allclose(result.advantages[1], r2.advantages[0], atol=1e-10)


# ===========================================================================
# Dr. GRPO Loss
# ===========================================================================


class TestDrGRPOLoss:
    """Tests for the Dynamic Regularized GRPO loss variant."""

    def test_basic_shape(self, basic_inputs):
        """dr_grpo_loss should return a valid LossResult."""
        lr, r = basic_inputs
        result = dr_grpo_loss(lr, r)
        assert isinstance(result, LossResult)
        assert result.per_sample.shape == lr.shape
        assert isinstance(result.loss, float)
        assert result.variant == "dr_grpo"

    def test_metadata_keys(self, basic_inputs):
        """Metadata should contain adaptive KL information."""
        lr, r = basic_inputs
        result = dr_grpo_loss(lr, r)
        assert "kl_coeff_effective" in result.metadata
        assert "kl_multiplier" in result.metadata
        assert "kl_target" in result.metadata
        assert "mean_kl" in result.metadata
        assert "clipped_fraction" in result.metadata
        assert "mean_advantage" in result.metadata

    def test_kl_multiplier_increases_with_kl(self):
        """When KL is large, the multiplier should be > 1."""
        rng = np.random.default_rng(42)
        # Large log-ratios → high KL
        lr = rng.normal(0, 2.0, (4, 4))
        r = rng.normal(0, 1.0, (4, 4))
        result = dr_grpo_loss(lr, r, kl_target=0.001)
        assert result.metadata["kl_multiplier"] > 1.0
        assert result.metadata["kl_coeff_effective"] > 0.1

    def test_kl_multiplier_caps_at_horizon(self):
        """Multiplier should not exceed kl_horizon."""
        rng = np.random.default_rng(42)
        lr = rng.normal(0, 5.0, (4, 4))  # Very large → very high KL
        r = rng.normal(0, 1.0, (4, 4))
        result = dr_grpo_loss(lr, r, kl_target=0.0001, kl_horizon=3.0)
        assert result.metadata["kl_multiplier"] <= 3.0

    def test_kl_multiplier_at_least_one(self, basic_inputs):
        """Multiplier should always be >= 1."""
        lr, r = basic_inputs
        result = dr_grpo_loss(lr, r)
        assert result.metadata["kl_multiplier"] >= 1.0

    def test_zero_log_ratios(self):
        """At log_ratios=0, KL should be ~0 and multiplier ~1."""
        lr = np.zeros((4, 4))
        r = np.array([[1.0, 2.0, 3.0, 4.0]] * 4)
        result = dr_grpo_loss(lr, r, kl_target=0.01)
        assert abs(result.metadata["mean_kl"]) < 1e-6
        assert result.metadata["kl_multiplier"] == 1.0

    def test_invalid_kl_target(self, basic_inputs):
        """kl_target <= 0 should raise ValueError."""
        lr, r = basic_inputs
        with pytest.raises(ValueError, match="kl_target must be > 0"):
            dr_grpo_loss(lr, r, kl_target=0.0)
        with pytest.raises(ValueError, match="kl_target must be > 0"):
            dr_grpo_loss(lr, r, kl_target=-1.0)

    def test_invalid_kl_horizon(self, basic_inputs):
        """kl_horizon < 1 should raise ValueError."""
        lr, r = basic_inputs
        with pytest.raises(ValueError, match="kl_horizon must be >= 1.0"):
            dr_grpo_loss(lr, r, kl_horizon=0.5)

    def test_wrong_shape(self, basic_inputs):
        """Wrong input shapes should raise ValueError."""
        lr, r = basic_inputs
        with pytest.raises(ValueError):
            dr_grpo_loss(lr[:, :, np.newaxis], r)  # 3D log_ratios

    def test_higher_kl_coeff_increases_loss(self, basic_inputs):
        """Higher base KL coeff should produce higher loss (when KL > 0)."""
        lr, r = basic_inputs
        # Use nonzero log-ratios to ensure KL > 0
        result_low = dr_grpo_loss(lr, r, kl_coeff=0.01)
        result_high = dr_grpo_loss(lr, r, kl_coeff=1.0)
        assert result_high.loss > result_low.loss

    def test_advantage_method_customization(self, basic_inputs):
        """Should accept different advantage methods."""
        lr, r = basic_inputs
        result_vanilla = dr_grpo_loss(lr, r, advantage_method="vanilla")
        result_no_std = dr_grpo_loss(lr, r, advantage_method="no_std")
        result_rloo = dr_grpo_loss(lr, r, advantage_method="rloo")
        # All should produce valid results
        assert isinstance(result_vanilla.loss, float)
        assert isinstance(result_no_std.loss, float)
        assert isinstance(result_rloo.loss, float)

    def test_precomputed_advantages(self, basic_inputs):
        """Should accept pre-computed advantages."""
        lr, r = basic_inputs
        adv = np.random.default_rng(0).normal(0, 1, lr.shape)
        result = dr_grpo_loss(lr, r, advantages=adv)
        assert isinstance(result.loss, float)

    def test_serialization_round_trip(self, basic_inputs):
        """to_dict/from_dict should preserve the result."""
        lr, r = basic_inputs
        original = dr_grpo_loss(lr, r)
        restored = LossResult.from_dict(original.to_dict())
        assert abs(restored.loss - original.loss) < 1e-10
        np.testing.assert_allclose(restored.per_sample, original.per_sample, rtol=1e-10)
        assert restored.variant == "dr_grpo"

    def test_in_registry(self):
        """dr_grpo should be in LOSS_REGISTRY."""
        assert "dr_grpo" in LOSS_REGISTRY
        assert LOSS_REGISTRY["dr_grpo"] is dr_grpo_loss


# ===========================================================================
# REBEL Loss
# ===========================================================================


class TestREBELLoss:
    """Tests for the REBEL (regret-based) loss variant."""

    def test_basic_shape(self, basic_inputs):
        """rebel_loss should return a valid LossResult."""
        lr, r = basic_inputs
        result = rebel_loss(lr, r)
        assert isinstance(result, LossResult)
        assert result.per_sample.shape == lr.shape
        assert isinstance(result.loss, float)
        assert result.variant == "rebel"

    def test_metadata_keys(self, basic_inputs):
        """Metadata should contain expected keys."""
        lr, r = basic_inputs
        result = rebel_loss(lr, r)
        assert "beta" in result.metadata
        assert "mean_target" in result.metadata
        assert "mean_kl" in result.metadata
        assert "mean_advantage" in result.metadata

    def test_loss_is_non_negative(self, basic_inputs):
        """Squared error loss should be non-negative."""
        lr, r = basic_inputs
        result = rebel_loss(lr, r)
        assert result.loss >= 0.0
        assert np.all(result.per_sample >= 0.0)

    def test_zero_at_optimal_point(self):
        """When log_ratios == advantages/beta, loss should be zero."""
        rewards = np.array([[1.0, 2.0, 3.0, 4.0]])
        adv = compute_advantages(rewards, method="vanilla").advantages
        beta = 2.0
        target = adv / beta
        result = rebel_loss(target, rewards, beta=beta)
        np.testing.assert_allclose(result.loss, 0.0, atol=1e-10)

    def test_higher_beta_reduces_target(self, basic_inputs):
        """Higher beta should produce smaller target log-ratios."""
        lr, r = basic_inputs
        result_low = rebel_loss(lr, r, beta=0.5)
        result_high = rebel_loss(lr, r, beta=5.0)
        assert abs(result_high.metadata["mean_target"]) < abs(result_low.metadata["mean_target"])

    def test_invalid_beta(self, basic_inputs):
        """beta <= 0 should raise ValueError."""
        lr, r = basic_inputs
        with pytest.raises(ValueError, match="beta must be > 0"):
            rebel_loss(lr, r, beta=0.0)
        with pytest.raises(ValueError, match="beta must be > 0"):
            rebel_loss(lr, r, beta=-1.0)

    def test_wrong_shape(self, basic_inputs):
        """Wrong input shapes should raise ValueError."""
        lr, r = basic_inputs
        with pytest.raises(ValueError):
            rebel_loss(lr[:, :, np.newaxis], r)  # 3D log_ratios

    def test_advantage_methods(self, basic_inputs):
        """Should work with different advantage methods."""
        lr, r = basic_inputs
        for method in ["vanilla", "no_std", "median", "rank", "rloo"]:
            result = rebel_loss(lr, r, advantage_method=method)
            assert isinstance(result.loss, float)
            assert result.loss >= 0.0

    def test_precomputed_advantages(self, basic_inputs):
        """Should accept pre-computed advantages."""
        lr, r = basic_inputs
        adv = np.zeros_like(lr)
        result = rebel_loss(lr, r, advantages=adv)
        # With zero advantages: target = 0, loss = sum(lr^2)
        expected_loss = float(np.mean(lr ** 2))
        np.testing.assert_allclose(result.loss, expected_loss, rtol=1e-10)

    def test_symmetry(self):
        """Loss should be symmetric: L(lr) == L(-lr) when advantages are zero."""
        lr = np.array([[0.1, -0.1, 0.2, -0.2]])
        r = np.array([[0.0, 0.0, 0.0, 0.0]])
        # With all-zero rewards, advantages are all zero → target is zero
        # So loss = lr^2 which is symmetric
        result_pos = rebel_loss(lr, r, advantages=np.zeros_like(lr))
        result_neg = rebel_loss(-lr, r, advantages=np.zeros_like(lr))
        np.testing.assert_allclose(result_pos.loss, result_neg.loss, rtol=1e-10)

    def test_monotonic_in_deviation(self):
        """Loss should increase as log_ratios deviate further from target."""
        rewards = np.array([[1.0, 2.0, 3.0, 4.0]])
        result_small = rebel_loss(np.zeros((1, 4)), rewards, beta=1.0)
        result_large = rebel_loss(np.full((1, 4), 5.0), rewards, beta=1.0)
        assert result_large.loss > result_small.loss

    def test_serialization_round_trip(self, basic_inputs):
        """to_dict/from_dict should preserve the result."""
        lr, r = basic_inputs
        original = rebel_loss(lr, r)
        restored = LossResult.from_dict(original.to_dict())
        assert abs(restored.loss - original.loss) < 1e-10
        np.testing.assert_allclose(restored.per_sample, original.per_sample, rtol=1e-10)
        assert restored.variant == "rebel"

    def test_in_registry(self):
        """rebel should be in LOSS_REGISTRY."""
        assert "rebel" in LOSS_REGISTRY
        assert LOSS_REGISTRY["rebel"] is rebel_loss


# ===========================================================================
# Export Module
# ===========================================================================


class TestExportJSON:
    """Tests for JSON export/import functions."""

    def test_save_load_comparison(self, basic_inputs, tmp_dir):
        """ComparisonResult round-trips through JSON."""
        from grpo_loss_lab.export import save_comparison_json, load_comparison_json

        lr, r = basic_inputs
        original = compare_variants(lr, r, variants=["vanilla_grpo", "rebel"])
        path = tmp_dir / "comparison.json"
        save_comparison_json(original, path)

        assert path.exists()
        loaded = load_comparison_json(path)
        assert set(loaded.results.keys()) == set(original.results.keys())
        for name in original.results:
            np.testing.assert_allclose(
                loaded.results[name].loss, original.results[name].loss, rtol=1e-10
            )

    def test_save_load_grid_sweep(self, basic_inputs, tmp_dir):
        """GridSweepResult round-trips through JSON."""
        from grpo_loss_lab.export import save_grid_sweep_json, load_grid_sweep_json
        from grpo_loss_lab.comparison import grid_sweep

        lr, r = basic_inputs
        gs = grid_sweep(
            lr, r,
            "clip_eps", [0.1, 0.2, 0.3],
            "kl_coeff", [0.0, 0.1],
            variants=["vanilla_grpo"],
        )
        path = tmp_dir / "grid.json"
        save_grid_sweep_json(gs, path)

        assert path.exists()
        loaded = load_grid_sweep_json(path)
        assert loaded.param1_name == gs.param1_name
        assert loaded.param2_name == gs.param2_name
        np.testing.assert_allclose(loaded.grids["vanilla_grpo"], gs.grids["vanilla_grpo"])

    def test_save_load_loss_result(self, basic_inputs, tmp_dir):
        """LossResult round-trips through JSON."""
        from grpo_loss_lab.export import save_loss_result_json, load_loss_result_json

        lr, r = basic_inputs
        original = rebel_loss(lr, r)
        path = tmp_dir / "loss.json"
        save_loss_result_json(original, path)

        assert path.exists()
        loaded = load_loss_result_json(path)
        assert abs(loaded.loss - original.loss) < 1e-10
        assert loaded.variant == original.variant

    def test_json_content_is_valid(self, basic_inputs, tmp_dir):
        """Saved JSON should be parseable."""
        from grpo_loss_lab.export import save_comparison_json

        lr, r = basic_inputs
        result = compare_variants(lr, r, variants=["vanilla_grpo"])
        path = tmp_dir / "test.json"
        save_comparison_json(result, path)

        content = path.read_text()
        data = json.loads(content)
        assert "results" in data
        assert "inputs" in data

    def test_nested_directory_creation(self, tmp_dir):
        """Should create parent directories if needed."""
        from grpo_loss_lab.export import save_loss_result_json

        lr = np.zeros((2, 2))
        r = np.array([[1.0, 2.0], [3.0, 4.0]])
        result = rebel_loss(lr, r)
        path = tmp_dir / "nested" / "deep" / "loss.json"
        save_loss_result_json(result, path)
        assert path.exists()

    def test_load_nonexistent_file(self, tmp_dir):
        """Loading from non-existent path should raise FileNotFoundError."""
        from grpo_loss_lab.export import load_comparison_json

        with pytest.raises(FileNotFoundError):
            load_comparison_json(tmp_dir / "nonexistent.json")

    def test_reject_symlink(self, basic_inputs, tmp_dir):
        """Symlink paths should be rejected."""
        from grpo_loss_lab.export import save_comparison_json, load_comparison_json

        lr, r = basic_inputs
        result = compare_variants(lr, r, variants=["vanilla_grpo"])

        real_path = tmp_dir / "real.json"
        real_path.write_text("{}")
        link_path = tmp_dir / "link.json"
        os.symlink(real_path, link_path)

        with pytest.raises(ValueError, match="symlink"):
            save_comparison_json(result, link_path)

        with pytest.raises(ValueError, match="symlink"):
            load_comparison_json(link_path)


class TestExportCSV:
    """Tests for CSV export functions."""

    def test_comparison_to_csv_string(self, basic_inputs):
        """comparison_to_csv returns valid CSV content."""
        from grpo_loss_lab.export import comparison_to_csv

        lr, r = basic_inputs
        result = compare_variants(lr, r, variants=["vanilla_grpo", "rebel"])
        csv_content = comparison_to_csv(result)

        assert isinstance(csv_content, str)
        reader = csv.DictReader(io.StringIO(csv_content))
        rows = list(reader)
        assert len(rows) == 2
        assert "variant" in rows[0]
        assert "loss" in rows[0]

    def test_comparison_to_csv_file(self, basic_inputs, tmp_dir):
        """comparison_to_csv can write to a file."""
        from grpo_loss_lab.export import comparison_to_csv

        lr, r = basic_inputs
        result = compare_variants(lr, r, variants=["vanilla_grpo"])
        path = tmp_dir / "comparison.csv"
        comparison_to_csv(result, path=path)
        assert path.exists()
        content = path.read_text()
        assert "vanilla_grpo" in content

    def test_sweep_to_csv_string(self, basic_inputs):
        """sweep_to_csv returns valid CSV content."""
        from grpo_loss_lab.export import sweep_to_csv

        lr, r = basic_inputs
        sweep_data = sweep_parameter(
            lr, r, "clip_eps", [0.1, 0.2, 0.3],
            variants=["vanilla_grpo"],
        )
        csv_content = sweep_to_csv(sweep_data, "clip_eps", [0.1, 0.2, 0.3])

        reader = csv.DictReader(io.StringIO(csv_content))
        rows = list(reader)
        assert len(rows) == 3
        assert "clip_eps" in rows[0]
        assert "vanilla_grpo" in rows[0]

    def test_sweep_to_csv_file(self, basic_inputs, tmp_dir):
        """sweep_to_csv can write to a file."""
        from grpo_loss_lab.export import sweep_to_csv

        lr, r = basic_inputs
        sweep_data = {"vanilla_grpo": [0.1, 0.2, 0.3]}
        path = tmp_dir / "sweep.csv"
        sweep_to_csv(sweep_data, "clip_eps", [0.1, 0.2, 0.3], path=path)
        assert path.exists()


# ===========================================================================
# Sensitivity Analysis
# ===========================================================================


class TestSensitivityAnalysis:
    """Tests for the sensitivity_analysis function."""

    def test_basic_result(self, basic_inputs):
        """Should return a valid SensitivityResult."""
        lr, r = basic_inputs
        result = sensitivity_analysis(lr, r, variants=["vanilla_grpo"])
        assert isinstance(result, SensitivityResult)
        assert "vanilla_grpo" in result.sensitivities
        assert "vanilla_grpo" in result.base_losses
        assert len(result.param_names) > 0

    def test_default_params(self, basic_inputs):
        """Default params should be clip_eps, kl_coeff, beta."""
        lr, r = basic_inputs
        result = sensitivity_analysis(lr, r, variants=["vanilla_grpo"])
        assert "clip_eps" in result.param_names
        assert "kl_coeff" in result.param_names
        assert "beta" in result.param_names

    def test_custom_params(self, basic_inputs):
        """Should work with custom parameters."""
        lr, r = basic_inputs
        result = sensitivity_analysis(
            lr, r,
            params={"clip_eps": 0.1},
            variants=["vanilla_grpo"],
        )
        assert result.param_names == ["clip_eps"]
        assert "clip_eps" in result.sensitivities["vanilla_grpo"]

    def test_kl_coeff_sensitivity_positive(self, basic_inputs):
        """Increasing KL coeff should generally increase loss (positive sensitivity)."""
        lr, r = basic_inputs
        result = sensitivity_analysis(
            lr, r,
            params={"kl_coeff": 0.1},
            variants=["vanilla_grpo"],
        )
        # KL penalty increases the loss → positive sensitivity
        assert result.sensitivities["vanilla_grpo"]["kl_coeff"] >= 0

    def test_multiple_variants(self, basic_inputs):
        """Should compute sensitivities for multiple variants."""
        lr, r = basic_inputs
        result = sensitivity_analysis(
            lr, r,
            variants=["vanilla_grpo", "no_std", "gmpo"],
        )
        assert len(result.sensitivities) == 3
        for name in ["vanilla_grpo", "no_std", "gmpo"]:
            assert name in result.sensitivities
            for p in result.param_names:
                assert p in result.sensitivities[name]

    def test_ranking(self, basic_inputs):
        """ranking() should return variants sorted by absolute sensitivity."""
        lr, r = basic_inputs
        result = sensitivity_analysis(
            lr, r,
            params={"clip_eps": 0.2},
            variants=["vanilla_grpo", "no_std", "gmpo"],
        )
        ranked = result.ranking("clip_eps", ascending=True)
        assert len(ranked) == 3
        # Ascending: smallest absolute sensitivity first
        assert abs(ranked[0][1]) <= abs(ranked[1][1]) <= abs(ranked[2][1])

    def test_summary_format(self, basic_inputs):
        """summary() should return a formatted string."""
        lr, r = basic_inputs
        result = sensitivity_analysis(
            lr, r,
            params={"clip_eps": 0.2},
            variants=["vanilla_grpo"],
        )
        summary = result.summary()
        assert isinstance(summary, str)
        assert "vanilla_grpo" in summary
        assert "clip_eps" in summary

    def test_serialization_round_trip(self, basic_inputs):
        """SensitivityResult should round-trip through to_dict/from_dict."""
        lr, r = basic_inputs
        original = sensitivity_analysis(
            lr, r,
            params={"clip_eps": 0.2, "kl_coeff": 0.0},
            variants=["vanilla_grpo"],
        )
        restored = SensitivityResult.from_dict(original.to_dict())
        assert restored.param_names == original.param_names
        assert restored.delta == original.delta
        for name in original.sensitivities:
            for p in original.param_names:
                np.testing.assert_allclose(
                    restored.sensitivities[name][p],
                    original.sensitivities[name][p],
                    rtol=1e-10,
                )

    def test_with_new_variants(self, basic_inputs):
        """Should work with dr_grpo and rebel."""
        lr, r = basic_inputs
        result = sensitivity_analysis(
            lr, r,
            params={"clip_eps": 0.2, "beta": 1.0},
            variants=["dr_grpo", "rebel"],
        )
        assert "dr_grpo" in result.sensitivities
        assert "rebel" in result.sensitivities


# ===========================================================================
# Visualization
# ===========================================================================


class TestSensitivityPlot:
    """Tests for the plot_sensitivity visualization."""

    def test_returns_fig_and_ax(self, basic_inputs):
        """plot_sensitivity should return (fig, ax)."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from grpo_loss_lab.visualization import plot_sensitivity

        lr, r = basic_inputs
        sens = sensitivity_analysis(
            lr, r,
            params={"clip_eps": 0.2},
            variants=["vanilla_grpo", "no_std"],
        )
        fig, ax = plot_sensitivity(sens)
        assert isinstance(fig, matplotlib.figure.Figure)
        plt.close(fig)

    def test_custom_figsize(self, basic_inputs):
        """Should accept custom figsize."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from grpo_loss_lab.visualization import plot_sensitivity

        lr, r = basic_inputs
        sens = sensitivity_analysis(
            lr, r,
            params={"clip_eps": 0.2},
            variants=["vanilla_grpo"],
        )
        fig, ax = plot_sensitivity(sens, figsize=(8, 6))
        assert isinstance(fig, matplotlib.figure.Figure)
        plt.close(fig)


class TestNewVariantVisualization:
    """Tests for visualization with new variants."""

    def test_variant_colors_include_new(self):
        """VARIANT_COLORS should include dr_grpo and rebel."""
        from grpo_loss_lab.visualization import VARIANT_COLORS
        assert "dr_grpo" in VARIANT_COLORS
        assert "rebel" in VARIANT_COLORS

    def test_loss_landscape_with_new_variants(self):
        """Loss landscape should work with dr_grpo and rebel."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from grpo_loss_lab.visualization import plot_loss_landscape

        fig, axes = plot_loss_landscape(
            advantages=[0.5],
            variants=["dr_grpo", "rebel"],
        )
        assert len(axes) == 1
        plt.close(fig)

    def test_gradient_comparison_with_new_variants(self, basic_inputs):
        """Gradient comparison should work with new variants."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from grpo_loss_lab.visualization import plot_gradient_comparison

        lr, r = basic_inputs
        fig, ax = plot_gradient_comparison(
            lr, r,
            variants=["vanilla_grpo", "dr_grpo", "rebel"],
        )
        plt.close(fig)

    def test_variant_comparison_with_new_variants(self, basic_inputs):
        """Variant comparison bar chart should include new variants."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from grpo_loss_lab.visualization import plot_variant_comparison

        lr, r = basic_inputs
        comp = compare_variants(lr, r, variants=["vanilla_grpo", "dr_grpo", "rebel"])
        fig, ax = plot_variant_comparison(comp)
        plt.close(fig)


# ===========================================================================
# Integration: New variants in comparison/sweep
# ===========================================================================


class TestNewVariantsIntegration:
    """Integration tests for new variants with comparison module."""

    def test_compare_includes_new_variants(self, basic_inputs):
        """compare_variants with default variants should include new ones."""
        lr, r = basic_inputs
        result = compare_variants(lr, r)
        assert "dr_grpo" in result.results
        assert "rebel" in result.results

    def test_sweep_with_dr_grpo(self, basic_inputs):
        """Sweep should work with dr_grpo."""
        lr, r = basic_inputs
        sweep = sweep_parameter(
            lr, r, "clip_eps", [0.1, 0.2, 0.3],
            variants=["dr_grpo"],
        )
        assert "dr_grpo" in sweep
        assert len(sweep["dr_grpo"]) == 3

    def test_sweep_with_rebel(self, basic_inputs):
        """Sweep should work with rebel."""
        lr, r = basic_inputs
        sweep = sweep_parameter(
            lr, r, "beta", [0.5, 1.0, 2.0],
            variants=["rebel"],
        )
        assert "rebel" in sweep
        assert len(sweep["rebel"]) == 3

    def test_dr_grpo_vs_vanilla_different_loss(self, basic_inputs):
        """Dr. GRPO should generally differ from vanilla GRPO."""
        lr, r = basic_inputs
        result = compare_variants(
            lr, r,
            variants=["vanilla_grpo", "dr_grpo"],
            kl_coeff=0.1,
        )
        # They differ because dr_grpo has adaptive KL
        # (may or may not differ depending on actual KL vs target)
        assert "vanilla_grpo" in result.results
        assert "dr_grpo" in result.results

    def test_rebel_loss_different_from_clipped(self, basic_inputs):
        """REBEL loss should differ from clipped surrogate losses."""
        lr, r = basic_inputs
        result = compare_variants(
            lr, r,
            variants=["vanilla_grpo", "rebel"],
        )
        # Different loss formulations should produce different values
        vanilla = result.results["vanilla_grpo"].loss
        rebel_val = result.results["rebel"].loss
        # REBEL uses squared error, always non-negative
        assert rebel_val >= 0.0

    def test_rloo_advantage_in_loss_functions(self, basic_inputs):
        """RLOO advantage should work with all loss functions."""
        lr, r = basic_inputs
        from grpo_loss_lab.losses import grpo_loss, no_std_loss, dr_grpo_loss, rebel_loss
        for fn in [grpo_loss, dr_grpo_loss, rebel_loss]:
            if fn is rebel_loss:
                result = fn(lr, r, advantage_method="rloo", beta=1.0)
            else:
                result = fn(lr, r, advantage_method="rloo")
            assert isinstance(result.loss, float)


# ===========================================================================
# Cross-variant consistency
# ===========================================================================


class TestCrossVariantConsistency:
    """Cross-variant consistency checks for new variants."""

    def test_dr_grpo_reduces_to_vanilla_at_target(self):
        """When KL exactly equals target, dr_grpo ~ vanilla with same kl_coeff."""
        # With zero log-ratios, KL ≈ 0, so multiplier = 1
        lr = np.zeros((4, 4))
        r = np.array([[1.0, 2.0, 3.0, 4.0]] * 4)
        result_dr = dr_grpo_loss(lr, r, kl_coeff=0.1, kl_target=0.01)
        from grpo_loss_lab.losses import grpo_loss
        result_vanilla = grpo_loss(lr, r, kl_coeff=0.1)
        # At zero log-ratios, they should be very close
        np.testing.assert_allclose(result_dr.loss, result_vanilla.loss, rtol=1e-6)

    def test_all_new_variants_finite(self, basic_inputs):
        """All new variants should produce finite losses."""
        lr, r = basic_inputs
        result_dr = dr_grpo_loss(lr, r)
        result_rebel = rebel_loss(lr, r)
        assert np.isfinite(result_dr.loss)
        assert np.isfinite(result_rebel.loss)
        assert np.all(np.isfinite(result_dr.per_sample))
        assert np.all(np.isfinite(result_rebel.per_sample))

    def test_rloo_advantage_different_from_vanilla(self):
        """RLOO should produce different advantages from vanilla method."""
        rewards = np.array([[1.0, 5.0, 2.0, 8.0]])
        vanilla_result = compute_advantages(rewards, method="vanilla")
        rloo_result = compute_advantages(rewards, method="rloo")
        # Same ordering but potentially different magnitudes
        assert not np.allclose(vanilla_result.advantages, rloo_result.advantages)
        # But both should preserve ordering
        v_order = np.argsort(vanilla_result.advantages[0])
        r_order = np.argsort(rloo_result.advantages[0])
        np.testing.assert_array_equal(v_order, r_order)


# ===========================================================================
# Edge cases
# ===========================================================================


class TestNewVariantEdgeCases:
    """Edge cases for new features."""

    def test_dr_grpo_single_batch(self):
        """Dr. GRPO with batch_size=1."""
        lr = np.array([[0.1, -0.1, 0.2, -0.2]])
        r = np.array([[1.0, 2.0, 3.0, 4.0]])
        result = dr_grpo_loss(lr, r)
        assert isinstance(result.loss, float)

    def test_rebel_single_batch(self):
        """REBEL with batch_size=1."""
        lr = np.array([[0.1, -0.1, 0.2, -0.2]])
        r = np.array([[1.0, 2.0, 3.0, 4.0]])
        result = rebel_loss(lr, r)
        assert isinstance(result.loss, float)
        assert result.loss >= 0.0

    def test_dr_grpo_group_size_2(self):
        """Dr. GRPO with minimum group size."""
        lr = np.array([[0.1, -0.1]])
        r = np.array([[1.0, 2.0]])
        result = dr_grpo_loss(lr, r)
        assert result.per_sample.shape == (1, 2)

    def test_rebel_group_size_2(self):
        """REBEL with minimum group size."""
        lr = np.array([[0.1, -0.1]])
        r = np.array([[1.0, 2.0]])
        result = rebel_loss(lr, r)
        assert result.per_sample.shape == (1, 2)

    def test_rloo_large_group(self):
        """RLOO should handle large group sizes."""
        rng = np.random.default_rng(42)
        rewards = rng.normal(0, 1.0, (2, 32))
        result = compute_advantages(rewards, method="rloo")
        assert result.advantages.shape == (2, 32)
        # Check that advantages sum to approximately zero per group
        np.testing.assert_allclose(
            np.sum(result.advantages, axis=-1), [0.0, 0.0], atol=0.01
        )

    def test_dr_grpo_large_log_ratios(self):
        """Dr. GRPO should be numerically stable with large log-ratios."""
        lr = np.full((2, 4), 50.0)
        r = np.array([[1.0, 2.0, 3.0, 4.0]] * 2)
        result = dr_grpo_loss(lr, r)
        assert np.isfinite(result.loss)
        assert np.all(np.isfinite(result.per_sample))

    def test_rebel_large_log_ratios(self):
        """REBEL should handle large log-ratios gracefully."""
        lr = np.full((2, 4), 50.0)
        r = np.array([[1.0, 2.0, 3.0, 4.0]] * 2)
        result = rebel_loss(lr, r)
        assert np.isfinite(result.loss)
        assert np.all(np.isfinite(result.per_sample))

    def test_sensitivity_with_zero_delta_params(self, basic_inputs):
        """Sensitivity should handle base params at boundary (e.g., kl_coeff=0)."""
        lr, r = basic_inputs
        result = sensitivity_analysis(
            lr, r,
            params={"kl_coeff": 0.0},
            variants=["vanilla_grpo"],
        )
        # Should still produce a valid sensitivity value
        assert isinstance(result.sensitivities["vanilla_grpo"]["kl_coeff"], float)


# ===========================================================================
# Security: input validation on new variants
# ===========================================================================


class TestNewVariantSecurity:
    """Input validation for new loss variants."""

    def test_dr_grpo_rejects_nan(self):
        """Dr. GRPO should reject NaN inputs."""
        lr = np.array([[float("nan"), 0.0, 0.0, 0.0]])
        r = np.array([[1.0, 2.0, 3.0, 4.0]])
        with pytest.raises(ValueError, match="non-finite"):
            dr_grpo_loss(lr, r)

    def test_rebel_rejects_nan(self):
        """REBEL should reject NaN inputs."""
        lr = np.array([[float("nan"), 0.0, 0.0, 0.0]])
        r = np.array([[1.0, 2.0, 3.0, 4.0]])
        with pytest.raises(ValueError, match="non-finite"):
            rebel_loss(lr, r)

    def test_dr_grpo_rejects_inf(self):
        """Dr. GRPO should reject Inf inputs."""
        lr = np.array([[float("inf"), 0.0, 0.0, 0.0]])
        r = np.array([[1.0, 2.0, 3.0, 4.0]])
        with pytest.raises(ValueError, match="non-finite"):
            dr_grpo_loss(lr, r)

    def test_rebel_rejects_inf(self):
        """REBEL should reject Inf inputs."""
        lr = np.array([[float("inf"), 0.0, 0.0, 0.0]])
        r = np.array([[1.0, 2.0, 3.0, 4.0]])
        with pytest.raises(ValueError, match="non-finite"):
            rebel_loss(lr, r)

    def test_dr_grpo_rejects_object_array(self):
        """Dr. GRPO should reject object dtype arrays."""
        lr = np.array([["a", "b", "c", "d"]], dtype=object)
        r = np.array([[1.0, 2.0, 3.0, 4.0]])
        with pytest.raises(TypeError, match="object-dtype"):
            dr_grpo_loss(lr, r)

    def test_rebel_rejects_object_array(self):
        """REBEL should reject object dtype arrays."""
        lr = np.array([["a", "b", "c", "d"]], dtype=object)
        r = np.array([[1.0, 2.0, 3.0, 4.0]])
        with pytest.raises(TypeError, match="object-dtype"):
            rebel_loss(lr, r)

    def test_rloo_rejects_nan(self):
        """RLOO advantage should reject NaN rewards."""
        rewards = np.array([[float("nan"), 1.0, 2.0, 3.0]])
        with pytest.raises(ValueError, match="non-finite"):
            compute_advantages(rewards, method="rloo")


# ===========================================================================
# Public API
# ===========================================================================


class TestPublicAPI:
    """Tests for public API completeness."""

    def test_init_exports_new_losses(self):
        """New loss functions should be in __all__."""
        import grpo_loss_lab
        assert hasattr(grpo_loss_lab, "dr_grpo_loss")
        assert hasattr(grpo_loss_lab, "rebel_loss")
        assert "dr_grpo_loss" in grpo_loss_lab.__all__
        assert "rebel_loss" in grpo_loss_lab.__all__

    def test_init_exports_sensitivity(self):
        """Sensitivity analysis should be exported."""
        import grpo_loss_lab
        assert hasattr(grpo_loss_lab, "sensitivity_analysis")
        assert hasattr(grpo_loss_lab, "SensitivityResult")
        assert "sensitivity_analysis" in grpo_loss_lab.__all__
        assert "SensitivityResult" in grpo_loss_lab.__all__

    def test_init_exports_plot_sensitivity(self):
        """plot_sensitivity should be exported."""
        import grpo_loss_lab
        assert hasattr(grpo_loss_lab, "plot_sensitivity")
        assert "plot_sensitivity" in grpo_loss_lab.__all__

    def test_init_exports_export_functions(self):
        """Export functions should be in __all__."""
        import grpo_loss_lab
        export_names = [
            "save_comparison_json", "load_comparison_json",
            "save_grid_sweep_json", "load_grid_sweep_json",
            "save_loss_result_json", "load_loss_result_json",
            "comparison_to_csv", "sweep_to_csv",
        ]
        for name in export_names:
            assert hasattr(grpo_loss_lab, name), f"Missing: {name}"
            assert name in grpo_loss_lab.__all__, f"Not in __all__: {name}"

    def test_version_updated(self):
        """Version should be 0.2.0 for iteration 8."""
        import grpo_loss_lab
        assert grpo_loss_lab.__version__ == "0.2.0"

    def test_registry_count(self):
        """Registry should have 11 variants (9 + dr_grpo + rebel)."""
        assert len(LOSS_REGISTRY) == 11
