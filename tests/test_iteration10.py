"""Iteration 10 tests: list_variants, CSV round-trip, visualization content
verification, RLOO advantage integration, mixed dtype handling, and README
consistency.

These tests cover:
1. list_variants() convenience function
2. CSV round-trip (write + read back) for comparison and sweep
3. Visualization content verification (axis labels, legends, data points)
4. RLOO advantage method integration with all loss variants
5. Mixed dtype input handling (float32/float64)
6. Version consistency across pyproject.toml and __init__.py
7. README variant table completeness
8. Public API __all__ consistency
"""

from __future__ import annotations

import csv
import io
import math
import re
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest

import grpo_loss_lab
from grpo_loss_lab import (
    LOSS_REGISTRY,
    AdvantageMethod,
    ComparisonResult,
    GridSweepResult,
    LossResult,
    SensitivityResult,
    VARIANT_COLORS,
    cispo_loss,
    clip_higher_loss,
    compare_variants,
    comparison_to_csv,
    compute_advantages,
    dapo_loss,
    dr_grpo_loss,
    gmpo_loss,
    grid_sweep,
    grpo_loss,
    gspo_loss,
    list_variants,
    load_comparison_csv,
    load_comparison_json,
    load_sweep_csv,
    no_std_loss,
    plot_advantage_distributions,
    plot_gradient_comparison,
    plot_grid_sweep,
    plot_loss_landscape,
    plot_parameter_sweep,
    plot_per_sample_heatmap,
    plot_sensitivity,
    plot_variant_comparison,
    rebel_loss,
    save_comparison_json,
    sensitivity_analysis,
    sequence_level_loss,
    sweep_parameter,
    sweep_to_csv,
    token_level_loss,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def rng():
    return np.random.default_rng(1234)


@pytest.fixture
def basic_2d(rng):
    return rng.normal(0, 0.3, (6, 4)), rng.normal(0, 1.0, (6, 4))


@pytest.fixture
def basic_3d(rng):
    lr = rng.normal(0, 0.3, (4, 3, 8))
    r = rng.normal(0, 1.0, (4, 3))
    mask = np.ones_like(lr)
    mask[:, :, -2:] = 0  # last 2 tokens masked
    return lr, r, mask


@pytest.fixture(autouse=True)
def _close_figures():
    """Close all matplotlib figures after each test."""
    yield
    plt.close("all")


# ===================================================================
# 1. list_variants() tests
# ===================================================================


class TestListVariants:
    """Tests for the list_variants() convenience function."""

    def test_returns_dict(self):
        result = list_variants()
        assert isinstance(result, dict)

    def test_keys_match_registry(self):
        result = list_variants()
        assert set(result.keys()) == set(LOSS_REGISTRY.keys())

    def test_all_descriptions_are_strings(self):
        for name, desc in list_variants().items():
            assert isinstance(desc, str), f"{name} has non-string description"
            assert len(desc) > 10, f"{name} has too-short description: {desc!r}"

    def test_all_11_variants_present(self):
        result = list_variants()
        assert len(result) == 11

    def test_description_content(self):
        """Ensure descriptions mention meaningful keywords."""
        result = list_variants()
        assert "symmetric" in result["vanilla_grpo"].lower() or "ppo" in result["vanilla_grpo"].lower()
        assert "asymmetric" in result["clip_higher"].lower()
        assert "token" in result["token_level"].lower()
        assert "median" in result["gmpo"].lower()
        assert "pairwise" in result["gspo"].lower() or "preference" in result["gspo"].lower()
        assert "contrastive" in result["cispo"].lower() or "infonce" in result["cispo"].lower()
        assert "adaptive" in result["dr_grpo"].lower() or "dynamic" in result["dr_grpo"].lower()
        assert "regret" in result["rebel"].lower() or "squared" in result["rebel"].lower()

    def test_importable_from_top_level(self):
        assert hasattr(grpo_loss_lab, "list_variants")
        assert "list_variants" in grpo_loss_lab.__all__


# ===================================================================
# 2. CSV round-trip tests
# ===================================================================


class TestCSVRoundTrip:
    """Tests for CSV export → import consistency."""

    def test_comparison_csv_roundtrip(self, basic_2d, tmp_path):
        lr, r = basic_2d
        result = compare_variants(lr, r, variants=["vanilla_grpo", "no_std", "gmpo"])
        csv_path = tmp_path / "comparison.csv"
        comparison_to_csv(result, csv_path)

        loaded = load_comparison_csv(csv_path)

        assert set(loaded.keys()) == {"vanilla_grpo", "no_std", "gmpo"}
        for name in loaded:
            assert "loss" in loaded[name]
            assert math.isclose(loaded[name]["loss"], result.results[name].loss, rel_tol=1e-6)

    def test_comparison_csv_metadata_preserved(self, basic_2d, tmp_path):
        lr, r = basic_2d
        result = compare_variants(lr, r, variants=["vanilla_grpo"])
        csv_path = tmp_path / "meta.csv"
        comparison_to_csv(result, csv_path)

        loaded = load_comparison_csv(csv_path)
        assert "mean_kl" in loaded["vanilla_grpo"]
        assert "clipped_fraction" in loaded["vanilla_grpo"]
        assert "mean_advantage" in loaded["vanilla_grpo"]

    def test_sweep_csv_roundtrip(self, basic_2d, tmp_path):
        lr, r = basic_2d
        param_values = [0.1, 0.15, 0.2, 0.25, 0.3]
        sweep_data = sweep_parameter(
            lr, r, "clip_eps", param_values,
            variants=["vanilla_grpo", "no_std"],
        )
        csv_path = tmp_path / "sweep.csv"
        sweep_to_csv(sweep_data, "clip_eps", param_values, csv_path)

        pname, pvals, loaded_data = load_sweep_csv(csv_path)

        assert pname == "clip_eps"
        assert len(pvals) == len(param_values)
        for i, (orig, loaded) in enumerate(zip(param_values, pvals)):
            assert math.isclose(orig, loaded, rel_tol=1e-6), f"param_values[{i}] mismatch"

        assert set(loaded_data.keys()) == set(sweep_data.keys())
        for variant in sweep_data:
            for i, (orig, loaded) in enumerate(zip(sweep_data[variant], loaded_data[variant])):
                assert math.isclose(orig, loaded, rel_tol=1e-6), f"{variant}[{i}] mismatch"

    def test_comparison_csv_as_string(self, basic_2d):
        lr, r = basic_2d
        result = compare_variants(lr, r, variants=["vanilla_grpo", "rebel"])
        csv_str = comparison_to_csv(result)
        assert isinstance(csv_str, str)
        assert "variant" in csv_str
        assert "vanilla_grpo" in csv_str
        assert "rebel" in csv_str

    def test_sweep_csv_as_string(self, basic_2d):
        lr, r = basic_2d
        sweep_data = sweep_parameter(
            lr, r, "clip_eps", [0.1, 0.2],
            variants=["vanilla_grpo"],
        )
        csv_str = sweep_to_csv(sweep_data, "clip_eps", [0.1, 0.2])
        assert isinstance(csv_str, str)
        assert "clip_eps" in csv_str

    def test_load_comparison_csv_missing_variant_col(self, tmp_path):
        csv_path = tmp_path / "bad.csv"
        csv_path.write_text("a,b,c\n1,2,3\n", encoding="utf-8")
        with pytest.raises(ValueError, match="variant"):
            load_comparison_csv(csv_path)

    def test_load_sweep_csv_too_few_columns(self, tmp_path):
        csv_path = tmp_path / "bad.csv"
        csv_path.write_text("param\n0.1\n", encoding="utf-8")
        with pytest.raises(ValueError, match="at least 2 columns"):
            load_sweep_csv(csv_path)

    def test_load_comparison_csv_file_not_found(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_comparison_csv(tmp_path / "nonexistent.csv")

    def test_load_sweep_csv_file_not_found(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_sweep_csv(tmp_path / "nonexistent.csv")

    def test_csv_roundtrip_with_gspo_cispo(self, basic_2d, tmp_path):
        """GSPO/CISPO have NaN metadata — ensure CSV handles it."""
        lr, r = basic_2d
        result = compare_variants(lr, r, variants=["gspo", "cispo", "vanilla_grpo"])
        csv_path = tmp_path / "mixed.csv"
        comparison_to_csv(result, csv_path)
        loaded = load_comparison_csv(csv_path)

        assert "gspo" in loaded
        assert "cispo" in loaded
        # GSPO loss should be finite
        assert math.isfinite(loaded["gspo"]["loss"])

    def test_export_imports_available(self):
        """New CSV load functions are in __all__."""
        assert "load_comparison_csv" in grpo_loss_lab.__all__
        assert "load_sweep_csv" in grpo_loss_lab.__all__


# ===================================================================
# 3. Visualization content verification
# ===================================================================


class TestVisualizationContent:
    """Verify that plot functions produce correct axis content."""

    def test_loss_landscape_axis_labels(self):
        fig, axes = plot_loss_landscape(
            advantages=[-0.5, 0.5],
            variants=["vanilla_grpo", "clip_higher"],
        )
        assert axes[0].get_ylabel() == "Loss (per sample)"
        for ax in axes:
            assert ax.get_xlabel() == "log ratio"

    def test_loss_landscape_titles_contain_advantages(self):
        advs = [-1.0, 0.0, 1.0]
        fig, axes = plot_loss_landscape(advantages=advs)
        for ax, a in zip(axes, advs):
            assert f"{a:.1f}" in ax.get_title()

    def test_loss_landscape_has_legend(self):
        fig, axes = plot_loss_landscape(
            advantages=[0.0],
            variants=["vanilla_grpo", "no_std"],
        )
        legend = axes[-1].get_legend()
        assert legend is not None
        labels = [t.get_text() for t in legend.get_texts()]
        assert "vanilla_grpo" in labels
        assert "no_std" in labels

    def test_loss_landscape_line_count(self):
        variants = ["vanilla_grpo", "clip_higher", "rebel"]
        fig, axes = plot_loss_landscape(
            advantages=[0.5],
            variants=variants,
        )
        # Each variant should produce one line
        lines = axes[0].get_lines()
        # Filter out reference lines (axhline/axvline)
        data_lines = [l for l in lines if len(l.get_xdata()) > 2]
        assert len(data_lines) == len(variants)

    def test_gradient_comparison_xlabel(self, basic_2d):
        lr, r = basic_2d
        fig, ax = plot_gradient_comparison(lr, r, variants=["vanilla_grpo", "no_std"])
        assert "gradient" in ax.get_xlabel().lower() or "∂" in ax.get_xlabel()

    def test_gradient_comparison_bar_count(self, basic_2d):
        lr, r = basic_2d
        variants = ["vanilla_grpo", "no_std", "gmpo"]
        fig, ax = plot_gradient_comparison(lr, r, variants=variants)
        bars = ax.patches
        assert len(bars) == len(variants)

    def test_advantage_distributions_subplot_count(self, basic_2d):
        _, r = basic_2d
        methods = ("vanilla", "no_std", "median", "rank")
        fig, axes = plot_advantage_distributions(r, methods=methods)
        assert len(axes) == len(methods)

    def test_advantage_distributions_titles(self, basic_2d):
        _, r = basic_2d
        methods = ("vanilla", "median")
        fig, axes = plot_advantage_distributions(r, methods=methods)
        for ax, method in zip(axes, methods):
            assert method in ax.get_title().lower()

    def test_variant_comparison_bar_count(self, basic_2d):
        lr, r = basic_2d
        result = compare_variants(lr, r, variants=["vanilla_grpo", "no_std", "rebel"])
        fig, ax = plot_variant_comparison(result)
        bars = ax.patches
        assert len(bars) == 3

    def test_variant_comparison_xlabel(self, basic_2d):
        lr, r = basic_2d
        result = compare_variants(lr, r, variants=["vanilla_grpo"])
        fig, ax = plot_variant_comparison(result)
        assert ax.get_xlabel() == "Loss"

    def test_parameter_sweep_line_count(self, basic_2d):
        lr, r = basic_2d
        variants = ["vanilla_grpo", "no_std"]
        fig, ax = plot_parameter_sweep(
            lr, r, "clip_eps", [0.1, 0.2, 0.3],
            variants=variants,
        )
        lines = ax.get_lines()
        assert len(lines) == len(variants)

    def test_parameter_sweep_xlabel_matches_param(self, basic_2d):
        lr, r = basic_2d
        fig, ax = plot_parameter_sweep(
            lr, r, "clip_eps", [0.1, 0.2],
            variants=["vanilla_grpo"],
        )
        assert ax.get_xlabel() == "clip_eps"

    def test_per_sample_heatmap_subplot_count(self, basic_2d):
        lr, r = basic_2d
        result = compare_variants(lr, r, variants=["vanilla_grpo", "no_std", "rebel"])
        fig, axes = plot_per_sample_heatmap(result)
        assert len(axes) == 3

    def test_per_sample_heatmap_titles(self, basic_2d):
        lr, r = basic_2d
        variants = ["vanilla_grpo", "gmpo"]
        result = compare_variants(lr, r, variants=variants)
        fig, axes = plot_per_sample_heatmap(result)
        titles = sorted([ax.get_title() for ax in axes])
        assert titles == sorted(variants)

    def test_per_sample_heatmap_empty(self):
        """Empty ComparisonResult should return placeholder figure."""
        result = ComparisonResult(results={}, inputs={})
        fig, axes = plot_per_sample_heatmap(result)
        assert len(axes) == 1
        # Should have placeholder text
        texts = axes[0].texts
        assert any("No variants" in t.get_text() for t in texts)

    def test_grid_sweep_subplot_count(self, basic_2d):
        lr, r = basic_2d
        grid = grid_sweep(
            lr, r, "clip_eps", [0.1, 0.2, 0.3],
            "kl_coeff", [0.0, 0.05, 0.1],
            variants=["vanilla_grpo", "no_std"],
        )
        fig, axes = plot_grid_sweep(grid)
        assert len(axes) == 2

    def test_grid_sweep_axis_labels(self, basic_2d):
        lr, r = basic_2d
        grid = grid_sweep(
            lr, r, "clip_eps", [0.1, 0.2],
            "kl_coeff", [0.0, 0.05],
            variants=["vanilla_grpo"],
        )
        fig, axes = plot_grid_sweep(grid)
        for ax in axes:
            assert ax.get_xlabel() == "kl_coeff"
            assert ax.get_ylabel() == "clip_eps"

    def test_sensitivity_heatmap_axis_labels(self, basic_2d):
        lr, r = basic_2d
        sens = sensitivity_analysis(
            lr, r,
            params={"clip_eps": 0.2, "kl_coeff": 0.0},
            variants=["vanilla_grpo", "no_std"],
        )
        fig, ax = plot_sensitivity(sens)
        # y-axis should have variant names
        ylabels = [t.get_text() for t in ax.get_yticklabels()]
        assert "vanilla_grpo" in ylabels
        assert "no_std" in ylabels

    def test_sensitivity_heatmap_has_annotations(self, basic_2d):
        lr, r = basic_2d
        sens = sensitivity_analysis(
            lr, r,
            params={"clip_eps": 0.2},
            variants=["vanilla_grpo"],
        )
        fig, ax = plot_sensitivity(sens)
        # Should have numeric annotations in cells
        texts = ax.texts
        assert len(texts) >= 1
        # At least one annotation should be a number
        assert any(re.match(r"-?\d+\.\d+", t.get_text()) for t in texts)

    def test_sensitivity_returns_fig_ax(self, basic_2d):
        lr, r = basic_2d
        sens = sensitivity_analysis(lr, r, variants=["vanilla_grpo", "no_std"])
        fig, ax = plot_sensitivity(sens)
        assert isinstance(fig, matplotlib.figure.Figure)
        assert isinstance(ax, matplotlib.axes.Axes)


# ===================================================================
# 4. RLOO advantage integration with all loss variants
# ===================================================================


class TestRLOOIntegration:
    """Test RLOO advantage method with all compatible loss variants."""

    def test_rloo_advantage_basic(self, rng):
        rewards = rng.normal(0, 1.0, (8, 4))
        result = compute_advantages(rewards, method="rloo")
        assert result.method == AdvantageMethod.RLOO
        assert result.advantages.shape == rewards.shape
        assert np.all(np.isfinite(result.advantages))

    def test_rloo_differs_from_vanilla(self, rng):
        rewards = rng.normal(0, 1.0, (8, 4))
        rloo = compute_advantages(rewards, method="rloo")
        vanilla = compute_advantages(rewards, method="vanilla")
        # RLOO has G/(G-1) amplification — should differ from vanilla
        assert not np.allclose(rloo.advantages, vanilla.advantages)

    def test_rloo_order_preservation(self, rng):
        """RLOO preserves reward ordering within each group."""
        rewards = rng.normal(0, 1.0, (10, 4))
        result = compute_advantages(rewards, method="rloo")
        for i in range(rewards.shape[0]):
            reward_order = np.argsort(rewards[i])
            adv_order = np.argsort(result.advantages[i])
            np.testing.assert_array_equal(reward_order, adv_order)

    def test_rloo_with_grpo_loss(self, basic_2d):
        lr, r = basic_2d
        result = grpo_loss(lr, r, advantage_method="rloo")
        assert np.isfinite(result.loss)
        assert result.per_sample.shape == lr.shape

    def test_rloo_with_clip_higher(self, basic_2d):
        lr, r = basic_2d
        result = clip_higher_loss(lr, r, advantage_method="rloo")
        assert np.isfinite(result.loss)

    def test_rloo_with_no_std_loss(self, basic_2d):
        """no_std overrides to no_std advantage, but precomputed RLOO works."""
        lr, r = basic_2d
        adv = compute_advantages(r, method="rloo").advantages
        result = no_std_loss(lr, r, advantages=adv)
        assert np.isfinite(result.loss)

    def test_rloo_with_dapo(self, basic_2d):
        lr, r = basic_2d
        result = dapo_loss(lr, r, advantage_method="rloo")
        assert np.isfinite(result.loss)

    def test_rloo_with_dr_grpo(self, basic_2d):
        lr, r = basic_2d
        result = dr_grpo_loss(lr, r, advantage_method="rloo")
        assert np.isfinite(result.loss)

    def test_rloo_with_rebel(self, basic_2d):
        lr, r = basic_2d
        result = rebel_loss(lr, r, advantage_method="rloo")
        assert np.isfinite(result.loss)

    def test_rloo_with_gmpo_precomputed(self, basic_2d):
        """GMPO normally uses median, but precomputed RLOO advantages work."""
        lr, r = basic_2d
        adv = compute_advantages(r, method="rloo").advantages
        result = gmpo_loss(lr, r, advantages=adv)
        assert np.isfinite(result.loss)

    def test_rloo_in_compare_variants(self, basic_2d):
        lr, r = basic_2d
        result = compare_variants(
            lr, r,
            variants=["vanilla_grpo", "no_std"],
            advantage_method="rloo",
        )
        assert all(np.isfinite(res.loss) for res in result.results.values())

    def test_rloo_group_size_2(self, rng):
        """RLOO with minimum group size (2)."""
        rewards = rng.normal(0, 1.0, (8, 2))
        result = compute_advantages(rewards, method="rloo")
        assert result.advantages.shape == rewards.shape
        assert np.all(np.isfinite(result.advantages))
        # With group_size=2, LOO baseline is just the other element
        for i in range(8):
            expected_0 = rewards[i, 0] - rewards[i, 1]  # r0 - r1
            expected_1 = rewards[i, 1] - rewards[i, 0]  # r1 - r0
            std = np.std(rewards[i]) + 1e-8
            np.testing.assert_allclose(
                result.advantages[i, 0], expected_0 / std, rtol=1e-6
            )
            np.testing.assert_allclose(
                result.advantages[i, 1], expected_1 / std, rtol=1e-6
            )

    def test_rloo_identical_rewards(self, rng):
        """Identical rewards → zero advantages with RLOO."""
        rewards = np.full((4, 4), 3.0)
        result = compute_advantages(rewards, method="rloo")
        np.testing.assert_allclose(result.advantages, 0.0, atol=1e-6)

    def test_rloo_batch_independence(self, rng):
        """RLOO computes independently per batch row."""
        r1 = rng.normal(0, 1.0, (1, 4))
        r2 = rng.normal(5, 2.0, (1, 4))
        combined = np.vstack([r1, r2])

        result_combined = compute_advantages(combined, method="rloo")
        result_r1 = compute_advantages(r1, method="rloo")
        result_r2 = compute_advantages(r2, method="rloo")

        np.testing.assert_allclose(
            result_combined.advantages[0], result_r1.advantages[0], rtol=1e-10
        )
        np.testing.assert_allclose(
            result_combined.advantages[1], result_r2.advantages[0], rtol=1e-10
        )


# ===================================================================
# 5. Mixed dtype handling
# ===================================================================


class TestMixedDtype:
    """Ensure float32 and other numeric dtypes are handled correctly."""

    def test_float32_inputs_accepted(self, rng):
        lr = rng.normal(0, 0.3, (4, 4)).astype(np.float32)
        r = rng.normal(0, 1.0, (4, 4)).astype(np.float32)
        result = grpo_loss(lr, r)
        assert np.isfinite(result.loss)

    def test_int_rewards_accepted(self, rng):
        lr = rng.normal(0, 0.3, (4, 4))
        r = np.array([[1, 2, 3, 4], [4, 3, 2, 1], [1, 1, 2, 2], [3, 1, 2, 4]])
        result = grpo_loss(lr, r)
        assert np.isfinite(result.loss)

    def test_float32_advantages(self, rng):
        rewards = rng.normal(0, 1.0, (4, 4)).astype(np.float32)
        result = compute_advantages(rewards, method="vanilla")
        assert result.advantages.shape == rewards.shape
        assert np.all(np.isfinite(result.advantages))

    def test_list_inputs(self, rng):
        lr = [[0.1, -0.1, 0.2, -0.2], [0.05, -0.05, 0.15, -0.15]]
        r = [[1.0, -1.0, 0.5, -0.5], [0.8, -0.8, 0.3, -0.3]]
        result = grpo_loss(lr, r)
        assert np.isfinite(result.loss)

    @pytest.mark.parametrize("variant", [v for v in LOSS_REGISTRY if v not in ("token_level", "sequence_level")])
    def test_float32_all_2d_variants(self, rng, variant):
        lr = rng.normal(0, 0.3, (4, 4)).astype(np.float32)
        r = rng.normal(0, 1.0, (4, 4)).astype(np.float32)
        fn = LOSS_REGISTRY[variant]
        kwargs = {}
        if variant in ("gspo", "cispo"):
            kwargs["beta"] = 1.0
        elif variant in ("clip_higher", "dapo"):
            kwargs["clip_eps_lo"] = 0.2
            kwargs["clip_eps_hi"] = 0.28
        elif variant == "rebel":
            kwargs["beta"] = 1.0
        else:
            kwargs["clip_eps"] = 0.2
        result = fn(lr, r, **kwargs)
        assert np.isfinite(result.loss)

    def test_float32_token_level(self, rng):
        lr = rng.normal(0, 0.3, (2, 3, 8)).astype(np.float32)
        r = rng.normal(0, 1.0, (2, 3)).astype(np.float32)
        result = token_level_loss(lr, r)
        assert np.isfinite(result.loss)


# ===================================================================
# 6. Version and metadata consistency
# ===================================================================


class TestProjectConsistency:
    """Ensure version, metadata, and __all__ are consistent."""

    def test_version_format(self):
        assert re.match(r"\d+\.\d+\.\d+", grpo_loss_lab.__version__)

    def test_pyproject_version_matches(self):
        pyproject_path = Path(__file__).parent.parent / "pyproject.toml"
        content = pyproject_path.read_text()
        match = re.search(r'version\s*=\s*"([^"]+)"', content)
        assert match is not None
        assert match.group(1) == grpo_loss_lab.__version__

    def test_all_exports_importable(self):
        for name in grpo_loss_lab.__all__:
            obj = getattr(grpo_loss_lab, name)
            assert obj is not None, f"{name} is None"

    def test_all_registered_variants_have_colors(self):
        for name in LOSS_REGISTRY:
            assert name in VARIANT_COLORS, f"Missing color for variant: {name}"

    def test_loss_registry_count(self):
        assert len(LOSS_REGISTRY) == 11

    def test_advantage_method_count(self):
        methods = list(AdvantageMethod)
        assert len(methods) == 6

    def test_readme_mentions_all_variants(self):
        readme_path = Path(__file__).parent.parent / "README.md"
        content = readme_path.read_text()
        for name in LOSS_REGISTRY:
            # Each variant function should appear in README
            fn = LOSS_REGISTRY[name]
            fn_name = fn.__name__
            assert fn_name in content, f"README missing function: {fn_name}"

    def test_readme_mentions_rloo(self):
        readme_path = Path(__file__).parent.parent / "README.md"
        content = readme_path.read_text()
        assert "RLOO" in content or "rloo" in content


# ===================================================================
# 7. Sensitivity analysis edge cases
# ===================================================================


class TestSensitivityEdgeCases:
    """Edge cases for sensitivity_analysis."""

    def test_single_param(self, basic_2d):
        lr, r = basic_2d
        sens = sensitivity_analysis(
            lr, r,
            params={"clip_eps": 0.2},
            variants=["vanilla_grpo"],
        )
        assert len(sens.param_names) == 1
        assert "clip_eps" in sens.param_names

    def test_many_params(self, basic_2d):
        lr, r = basic_2d
        sens = sensitivity_analysis(
            lr, r,
            params={"clip_eps": 0.2, "kl_coeff": 0.05, "beta": 1.0},
        )
        assert len(sens.param_names) == 3

    def test_sensitivity_summary_format(self, basic_2d):
        lr, r = basic_2d
        sens = sensitivity_analysis(
            lr, r,
            params={"clip_eps": 0.2, "kl_coeff": 0.0},
            variants=["vanilla_grpo", "no_std"],
        )
        summary = sens.summary()
        assert "Variant" in summary
        assert "Base Loss" in summary
        assert "vanilla_grpo" in summary
        assert "no_std" in summary

    def test_sensitivity_ranking(self, basic_2d):
        lr, r = basic_2d
        sens = sensitivity_analysis(
            lr, r,
            params={"clip_eps": 0.2},
            variants=["vanilla_grpo", "no_std", "gmpo"],
        )
        ranking = sens.ranking("clip_eps")
        assert len(ranking) == 3
        # Ascending by default — least sensitive first
        assert abs(ranking[0][1]) <= abs(ranking[-1][1])

    def test_sensitivity_serialization_roundtrip(self, basic_2d):
        lr, r = basic_2d
        sens = sensitivity_analysis(
            lr, r,
            params={"clip_eps": 0.2, "kl_coeff": 0.0},
            variants=["vanilla_grpo", "no_std"],
        )
        d = sens.to_dict()
        restored = SensitivityResult.from_dict(d)
        assert restored.param_names == sens.param_names
        assert restored.delta == sens.delta
        for name in sens.sensitivities:
            for p in sens.param_names:
                assert math.isclose(
                    restored.sensitivities[name][p],
                    sens.sensitivities[name][p],
                    rel_tol=1e-10,
                )

    def test_sensitivity_zero_delta_raises(self, basic_2d):
        """Zero delta should raise ValueError (fail-fast on invalid input)."""
        lr, r = basic_2d
        with pytest.raises(ValueError, match="delta must be > 0"):
            sensitivity_analysis(
                lr, r,
                params={"clip_eps": 0.2},
                variants=["vanilla_grpo"],
                delta=0.0,
            )

    def test_sensitivity_negative_delta_raises(self, basic_2d):
        """Negative delta should also raise ValueError."""
        lr, r = basic_2d
        with pytest.raises(ValueError, match="delta must be > 0"):
            sensitivity_analysis(
                lr, r,
                params={"clip_eps": 0.2},
                variants=["vanilla_grpo"],
                delta=-0.01,
            )


# ===================================================================
# 8. Additional integration tests
# ===================================================================


class TestIntegration:
    """Cross-module integration tests."""

    def test_full_pipeline(self, basic_2d, tmp_path):
        """Complete pipeline: compare → visualize → export → load."""
        lr, r = basic_2d

        # 1. Compare
        result = compare_variants(lr, r)
        assert len(result.results) > 0

        # 2. Visualize
        fig, ax = plot_variant_comparison(result)
        assert isinstance(fig, matplotlib.figure.Figure)

        # 3. Export to JSON
        json_path = tmp_path / "result.json"
        save_comparison_json(result, json_path)
        loaded = load_comparison_json(json_path)
        assert set(loaded.results.keys()) == set(result.results.keys())

        # 4. Export to CSV
        csv_path = tmp_path / "result.csv"
        comparison_to_csv(result, csv_path)
        csv_loaded = load_comparison_csv(csv_path)
        for name in result.results:
            assert math.isclose(csv_loaded[name]["loss"], result.results[name].loss, rel_tol=1e-6)

        plt.close("all")

    def test_sweep_pipeline(self, basic_2d, tmp_path):
        """Complete sweep pipeline: sweep → plot → export → load."""
        lr, r = basic_2d
        param_values = [0.1, 0.2, 0.3]

        # 1. Sweep
        sweep_data = sweep_parameter(
            lr, r, "clip_eps", param_values,
            variants=["vanilla_grpo", "no_std"],
        )

        # 2. Visualize
        fig, ax = plot_parameter_sweep(
            lr, r, "clip_eps", param_values,
            variants=["vanilla_grpo", "no_std"],
        )
        assert isinstance(fig, matplotlib.figure.Figure)

        # 3. Export to CSV
        csv_path = tmp_path / "sweep.csv"
        sweep_to_csv(sweep_data, "clip_eps", param_values, csv_path)
        pname, pvals, loaded = load_sweep_csv(csv_path)
        assert pname == "clip_eps"
        assert len(pvals) == 3

        plt.close("all")

    def test_grid_sweep_pipeline(self, basic_2d, tmp_path):
        """Complete grid sweep pipeline: grid → plot → export → load."""
        lr, r = basic_2d

        # 1. Grid sweep
        grid = grid_sweep(
            lr, r, "clip_eps", [0.1, 0.2],
            "kl_coeff", [0.0, 0.05],
            variants=["vanilla_grpo"],
        )

        # 2. Visualize
        fig, axes = plot_grid_sweep(grid)
        assert len(axes) == 1

        # 3. Export JSON round-trip
        from grpo_loss_lab import save_grid_sweep_json, load_grid_sweep_json
        json_path = tmp_path / "grid.json"
        save_grid_sweep_json(grid, json_path)
        loaded = load_grid_sweep_json(json_path)
        np.testing.assert_array_almost_equal(
            loaded.grids["vanilla_grpo"],
            grid.grids["vanilla_grpo"],
        )

        plt.close("all")

    def test_3d_full_pipeline(self, basic_3d):
        """3D input with mask through comparison pipeline."""
        lr, r, mask = basic_3d
        result = compare_variants(lr, r, mask=mask)
        # token_level and sequence_level should be present
        assert "token_level" in result.results
        assert "sequence_level" in result.results
        # All losses finite
        for name, res in result.results.items():
            assert np.isfinite(res.loss), f"{name} loss is not finite"

    def test_all_variants_with_all_advantage_methods(self, basic_2d):
        """Cross-product: all 2D variants × all applicable advantage methods."""
        lr, r = basic_2d
        clip_variants = ["vanilla_grpo", "clip_higher", "dapo", "dr_grpo"]
        methods = ["vanilla", "no_std", "raw", "median", "rank", "rloo"]

        for variant in clip_variants:
            for method in methods:
                fn = LOSS_REGISTRY[variant]
                kwargs = {}
                if variant in ("clip_higher", "dapo"):
                    kwargs["clip_eps_lo"] = 0.2
                    kwargs["clip_eps_hi"] = 0.28
                elif variant == "dr_grpo":
                    kwargs["clip_eps"] = 0.2
                    kwargs["kl_coeff"] = 0.1
                else:
                    kwargs["clip_eps"] = 0.2

                result = fn(lr, r, advantage_method=method, **kwargs)
                assert np.isfinite(result.loss), (
                    f"{variant} with {method} produced non-finite loss"
                )

    def test_rebel_with_all_advantage_methods(self, basic_2d):
        lr, r = basic_2d
        for method in ["vanilla", "no_std", "raw", "median", "rank", "rloo"]:
            result = rebel_loss(lr, r, advantage_method=method)
            assert np.isfinite(result.loss), (
                f"rebel with {method} produced non-finite loss"
            )


# ===================================================================
# 9. Edge cases for new features
# ===================================================================


class TestEdgeCasesNew:
    """Edge cases for features added in iteration 10."""

    def test_list_variants_is_snapshot(self):
        """list_variants() returns a fresh dict, not a reference."""
        a = list_variants()
        b = list_variants()
        assert a is not b
        assert a == b

    def test_comparison_csv_empty_metadata(self, tmp_path):
        """Variant with minimal metadata should still CSV round-trip."""
        result = ComparisonResult(
            results={
                "test_variant": LossResult(
                    loss=0.5,
                    per_sample=np.array([[0.5, 0.5]]),
                    metadata={},
                    variant="test_variant",
                ),
            },
            inputs={"log_ratios": np.zeros((1, 2)), "rewards": np.zeros((1, 2))},
        )
        csv_path = tmp_path / "empty_meta.csv"
        comparison_to_csv(result, csv_path)
        loaded = load_comparison_csv(csv_path)
        assert "test_variant" in loaded
        assert math.isclose(loaded["test_variant"]["loss"], 0.5)

    def test_sweep_csv_single_value(self, basic_2d, tmp_path):
        """Single parameter value sweep CSV round-trip."""
        lr, r = basic_2d
        sweep_data = sweep_parameter(
            lr, r, "clip_eps", [0.2],
            variants=["vanilla_grpo"],
        )
        csv_path = tmp_path / "single.csv"
        sweep_to_csv(sweep_data, "clip_eps", [0.2], csv_path)
        pname, pvals, loaded = load_sweep_csv(csv_path)
        assert len(pvals) == 1
        assert len(loaded["vanilla_grpo"]) == 1

    def test_large_comparison_csv(self, rng, tmp_path):
        """Comparison with all variants CSV round-trip."""
        lr = rng.normal(0, 0.3, (8, 4))
        r = rng.normal(0, 1.0, (8, 4))
        result = compare_variants(lr, r)
        csv_path = tmp_path / "all.csv"
        comparison_to_csv(result, csv_path)
        loaded = load_comparison_csv(csv_path)
        for name in result.results:
            assert name in loaded
            assert math.isclose(loaded[name]["loss"], result.results[name].loss, rel_tol=1e-6)

    def test_visualization_with_all_11_variants(self, basic_2d):
        """Loss landscape with all 2D-compatible variants."""
        fig, axes = plot_loss_landscape(
            advantages=[0.0],
            variants=[v for v in LOSS_REGISTRY if v not in ("token_level", "sequence_level")],
        )
        # 9 2D-compatible variants
        lines = [l for l in axes[0].get_lines() if len(l.get_xdata()) > 2]
        assert len(lines) == 9

    def test_rloo_large_group(self, rng):
        """RLOO with large group size."""
        rewards = rng.normal(0, 1.0, (4, 32))
        result = compute_advantages(rewards, method="rloo")
        assert result.advantages.shape == (4, 32)
        assert np.all(np.isfinite(result.advantages))

    def test_rloo_3d_rewards(self, rng):
        """RLOO with 3D-shaped rewards (batch, extra, group)."""
        rewards = rng.normal(0, 1.0, (2, 3, 4))
        result = compute_advantages(rewards, method="rloo")
        assert result.advantages.shape == (2, 3, 4)
        assert np.all(np.isfinite(result.advantages))
