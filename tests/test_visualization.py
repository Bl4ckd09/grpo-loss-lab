"""Tests for visualization module.

These tests verify that plot functions run without error and return
the expected matplotlib objects. They don't verify visual correctness
(that's best done via manual inspection or snapshot testing).
"""

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for CI

import matplotlib.figure
import matplotlib.pyplot as plt
import numpy as np
import pytest

from grpo_loss_lab.comparison import compare_variants
from grpo_loss_lab.visualization import (
    plot_advantage_distributions,
    plot_gradient_comparison,
    plot_loss_landscape,
    plot_parameter_sweep,
    plot_variant_comparison,
)


@pytest.fixture(autouse=True)
def close_plots():
    """Close all matplotlib figures after each test."""
    yield
    plt.close("all")


@pytest.fixture
def basic_inputs():
    rng = np.random.default_rng(42)
    log_ratios = rng.normal(0, 0.3, (4, 4))
    rewards = rng.normal(0, 1, (4, 4))
    return log_ratios, rewards


class TestPlotLossLandscape:
    def test_returns_fig_and_axes(self):
        fig, axes = plot_loss_landscape()
        assert isinstance(fig, matplotlib.figure.Figure)
        assert len(axes) == 5  # 5 advantage values by default

    def test_custom_advantages(self):
        fig, axes = plot_loss_landscape(advantages=[-1.0, 0.0, 1.0])
        assert len(axes) == 3

    def test_single_advantage(self):
        fig, axes = plot_loss_landscape(advantages=[0.5])
        assert len(axes) == 1

    def test_custom_variants(self):
        fig, axes = plot_loss_landscape(variants=["vanilla_grpo", "no_std"])
        assert isinstance(fig, matplotlib.figure.Figure)

    def test_custom_range(self):
        fig, axes = plot_loss_landscape(log_ratio_range=(-2.0, 2.0))
        assert isinstance(fig, matplotlib.figure.Figure)


class TestPlotGradientComparison:
    def test_returns_fig_and_ax(self, basic_inputs):
        log_ratios, rewards = basic_inputs
        fig, ax = plot_gradient_comparison(log_ratios, rewards)
        assert isinstance(fig, matplotlib.figure.Figure)

    def test_custom_variants(self, basic_inputs):
        log_ratios, rewards = basic_inputs
        fig, ax = plot_gradient_comparison(
            log_ratios, rewards, variants=["vanilla_grpo", "gspo"],
        )
        assert isinstance(fig, matplotlib.figure.Figure)


class TestPlotAdvantageDistributions:
    def test_returns_fig_and_axes(self, basic_inputs):
        _, rewards = basic_inputs
        fig, axes = plot_advantage_distributions(rewards)
        assert isinstance(fig, matplotlib.figure.Figure)
        assert len(axes) == 4  # 4 methods by default

    def test_custom_methods(self, basic_inputs):
        _, rewards = basic_inputs
        fig, axes = plot_advantage_distributions(rewards, methods=["vanilla", "rank"])
        assert len(axes) == 2


class TestPlotVariantComparison:
    def test_returns_fig_and_ax(self, basic_inputs):
        log_ratios, rewards = basic_inputs
        comparison = compare_variants(log_ratios, rewards)
        fig, ax = plot_variant_comparison(comparison)
        assert isinstance(fig, matplotlib.figure.Figure)


class TestPlotParameterSweep:
    def test_returns_fig_and_ax(self, basic_inputs):
        log_ratios, rewards = basic_inputs
        fig, ax = plot_parameter_sweep(
            log_ratios, rewards,
            "clip_eps", [0.1, 0.2, 0.3],
            variants=["vanilla_grpo", "no_std"],
        )
        assert isinstance(fig, matplotlib.figure.Figure)
