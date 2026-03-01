"""Matplotlib-based visualization for GRPO loss variant analysis.

All functions return ``(fig, ax)`` tuples so callers can further customize
plots or embed them in dashboards.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from grpo_loss_lab.comparison import (
    ComparisonResult,
    GridSweepResult,
    SensitivityResult,
    compare_variants,
    sweep_parameter,
)
from grpo_loss_lab.losses import LOSS_REGISTRY, LossResult


# ---------------------------------------------------------------------------
# Color palette for consistent variant coloring
# ---------------------------------------------------------------------------

VARIANT_COLORS: Dict[str, str] = {
    "vanilla_grpo": "#1f77b4",
    "clip_higher": "#ff7f0e",
    "token_level": "#2ca02c",
    "sequence_level": "#d62728",
    "no_std": "#9467bd",
    "gspo": "#8c564b",
    "gmpo": "#e377c2",
    "cispo": "#7f7f7f",
    "dapo": "#bcbd22",
    "dr_grpo": "#17becf",
    "rebel": "#aec7e8",
}


def _get_color(variant: str) -> str:
    return VARIANT_COLORS.get(variant, "#17becf")


# ---------------------------------------------------------------------------
# Loss landscape: loss as a function of log-ratio for fixed advantage
# ---------------------------------------------------------------------------

def plot_loss_landscape(
    advantages: Sequence[float] = (-1.0, -0.5, 0.0, 0.5, 1.0),
    log_ratio_range: Tuple[float, float] = (-1.0, 1.0),
    variants: Optional[Sequence[str]] = None,
    clip_eps: float = 0.2,
    n_points: int = 200,
    figsize: Tuple[float, float] = (14, 5),
) -> Tuple[matplotlib.figure.Figure, np.ndarray]:
    """Plot per-sample loss as a function of log-ratio for fixed advantages.

    Creates one subplot per advantage value, with curves for each variant.

    Parameters
    ----------
    advantages : sequence of float
        Advantage values to plot.
    log_ratio_range : (lo, hi)
        Range of log-ratios on the x-axis.
    variants : sequence of str, optional
        Variants to include. Defaults to 2D-compatible variants.
    clip_eps : float
        Clipping epsilon.
    n_points : int
        Number of log-ratio samples.
    figsize : (w, h)
        Figure size.

    Returns
    -------
    (fig, axes)
    """
    if variants is None:
        variants = [v for v in LOSS_REGISTRY if v not in ("token_level", "sequence_level")]

    log_ratios = np.linspace(log_ratio_range[0], log_ratio_range[1], n_points)

    n_adv = len(advantages)
    fig, axes = plt.subplots(1, n_adv, figsize=figsize, sharey=True)
    if n_adv == 1:
        axes = np.array([axes])

    for ax, adv_val in zip(axes, advantages):
        for variant_name in variants:
            losses = _compute_landscape_curve(
                log_ratios, adv_val, variant_name, clip_eps=clip_eps,
            )
            ax.plot(
                log_ratios, losses,
                label=variant_name,
                color=_get_color(variant_name),
                linewidth=1.5,
            )
        ax.set_title(f"A = {adv_val:.1f}")
        ax.set_xlabel("log ratio")
        ax.axhline(0, color="gray", linewidth=0.5, linestyle="--")
        ax.axvline(0, color="gray", linewidth=0.5, linestyle="--")
        ax.grid(True, alpha=0.3)

    axes[0].set_ylabel("Loss (per sample)")
    axes[-1].legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=8)
    fig.suptitle("Loss Landscape: Loss vs Log-Ratio", fontsize=13)
    fig.tight_layout()
    return fig, axes


def _compute_landscape_curve(
    log_ratios_1d: np.ndarray,
    advantage: float,
    variant: str,
    clip_eps: float = 0.2,
) -> np.ndarray:
    """Compute loss curve for a single advantage value and variant."""
    n = len(log_ratios_1d)
    # Shape: (n, 2) — batch=n, group=2 (dummy group for compatibility)
    lr = np.stack([log_ratios_1d, np.zeros(n)], axis=-1)  # (n, 2)
    # Rewards that produce the desired advantage after vanilla normalization:
    # For group of 2: advantages are [+a, -a] when rewards differ.
    # We use pre-computed advantages directly.
    rewards = np.ones((n, 2))  # dummy; we pass advantages directly
    adv = np.stack([np.full(n, advantage), np.zeros(n)], axis=-1)

    fn = LOSS_REGISTRY[variant]

    if variant in ("gspo", "cispo"):
        # These don't accept `advantages` kwarg the same way;
        # use log_ratios as scores and set rewards to produce correct ordering
        rewards_custom = np.stack(
            [np.full(n, 1.0 if advantage >= 0 else -1.0), np.zeros(n)],
            axis=-1,
        )
        result = fn(lr, rewards_custom, beta=1.0)
    elif variant in ("clip_higher", "dapo"):
        result = fn(lr, rewards, advantages=adv, clip_eps_lo=clip_eps, clip_eps_hi=clip_eps * 1.4)
    elif variant == "rebel":
        result = fn(lr, rewards, advantages=adv, beta=1.0)
    else:
        result = fn(lr, rewards, advantages=adv, clip_eps=clip_eps)

    # Return first-column losses (the non-zero advantage column)
    return result.per_sample[:, 0]


# ---------------------------------------------------------------------------
# Gradient comparison
# ---------------------------------------------------------------------------

def plot_gradient_comparison(
    log_ratios: np.ndarray,
    rewards: np.ndarray,
    *,
    variants: Optional[Sequence[str]] = None,
    clip_eps: float = 0.2,
    figsize: Tuple[float, float] = (10, 6),
) -> Tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]:
    """Bar chart comparing gradient magnitudes across variants.

    Computes numerical gradient ∂L/∂(log_ratio) at the given point
    for each variant and response.

    Parameters
    ----------
    log_ratios : (batch, group) array
    rewards : (batch, group) array
    variants : optional subset of variants
    """
    if variants is None:
        variants = [v for v in LOSS_REGISTRY if v not in ("token_level", "sequence_level")]

    log_ratios = np.asarray(log_ratios, dtype=np.float64)
    rewards = np.asarray(rewards, dtype=np.float64)
    delta = 1e-5

    gradients = {}
    for name in variants:
        fn = LOSS_REGISTRY[name]
        lr_plus = log_ratios + delta
        lr_minus = log_ratios - delta

        kwargs: Dict[str, Any] = {}
        if name in ("gspo", "cispo"):
            kwargs["beta"] = 1.0
        elif name in ("clip_higher", "dapo"):
            kwargs["clip_eps_lo"] = clip_eps
            kwargs["clip_eps_hi"] = clip_eps * 1.4
        elif name == "rebel":
            kwargs["beta"] = 1.0
        else:
            kwargs["clip_eps"] = clip_eps

        loss_plus = fn(lr_plus, rewards, **kwargs).loss
        loss_minus = fn(lr_minus, rewards, **kwargs).loss
        gradients[name] = (loss_plus - loss_minus) / (2 * delta)

    fig, ax = plt.subplots(figsize=figsize)
    names = list(gradients.keys())
    values = [gradients[n] for n in names]
    colors = [_get_color(n) for n in names]

    bars = ax.barh(names, values, color=colors, edgecolor="white", linewidth=0.5)
    ax.set_xlabel("∂L/∂(log_ratio)  (numerical gradient)")
    ax.set_title("Gradient Magnitude Comparison")
    ax.axvline(0, color="black", linewidth=0.8)
    ax.grid(True, axis="x", alpha=0.3)
    fig.tight_layout()
    return fig, ax


# ---------------------------------------------------------------------------
# Advantage distributions
# ---------------------------------------------------------------------------

def plot_advantage_distributions(
    rewards: np.ndarray,
    methods: Sequence[str] = ("vanilla", "no_std", "median", "rank"),
    figsize: Tuple[float, float] = (12, 4),
) -> Tuple[matplotlib.figure.Figure, np.ndarray]:
    """Histogram of advantage values under different normalization methods.

    Parameters
    ----------
    rewards : (batch, group) array
    methods : which AdvantageMethod values to compare
    """
    from grpo_loss_lab.advantages import compute_advantages

    n = len(methods)
    fig, axes = plt.subplots(1, n, figsize=figsize, sharey=True)
    if n == 1:
        axes = np.array([axes])

    for ax, method in zip(axes, methods):
        result = compute_advantages(rewards, method=method)
        ax.hist(result.advantages.ravel(), bins=30, alpha=0.7, edgecolor="white")
        ax.set_title(f"{method}")
        ax.set_xlabel("Advantage")
        ax.axvline(0, color="red", linewidth=0.8, linestyle="--")
        ax.grid(True, alpha=0.3)

    axes[0].set_ylabel("Count")
    fig.suptitle("Advantage Distributions by Method", fontsize=13)
    fig.tight_layout()
    return fig, axes


# ---------------------------------------------------------------------------
# Variant comparison bar chart
# ---------------------------------------------------------------------------

def plot_variant_comparison(
    comparison: ComparisonResult,
    figsize: Tuple[float, float] = (10, 5),
) -> Tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]:
    """Bar chart of scalar loss values from a ComparisonResult.

    Parameters
    ----------
    comparison : ComparisonResult
        Output of :func:`compare_variants`.
    """
    ranked = comparison.ranked(ascending=True)
    names = [name for name, _ in ranked]
    values = [val for _, val in ranked]
    colors = [_get_color(n) for n in names]

    fig, ax = plt.subplots(figsize=figsize)
    ax.barh(names, values, color=colors, edgecolor="white", linewidth=0.5)
    ax.set_xlabel("Loss")
    ax.set_title("GRPO Variant Loss Comparison")
    ax.grid(True, axis="x", alpha=0.3)

    # Annotate values
    for bar, val in zip(ax.patches, values):
        ax.text(
            bar.get_width() + 0.002,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.4f}",
            va="center",
            fontsize=9,
        )

    fig.tight_layout()
    return fig, ax


# ---------------------------------------------------------------------------
# Parameter sweep plot
# ---------------------------------------------------------------------------

def plot_parameter_sweep(
    log_ratios: np.ndarray,
    rewards: np.ndarray,
    param_name: str,
    param_values: Sequence[float],
    *,
    variants: Optional[Sequence[str]] = None,
    figsize: Tuple[float, float] = (10, 6),
    **kwargs: Any,
) -> Tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]:
    """Plot loss vs parameter value for multiple variants.

    Parameters
    ----------
    param_name : str
        Parameter to sweep.
    param_values : sequence of float
        Values to try.
    """
    sweep = sweep_parameter(
        log_ratios, rewards, param_name, param_values,
        variants=variants, base_kwargs=kwargs,
    )

    fig, ax = plt.subplots(figsize=figsize)
    for name, losses in sweep.items():
        ax.plot(
            param_values, losses,
            label=name,
            color=_get_color(name),
            marker="o",
            markersize=3,
            linewidth=1.5,
        )

    ax.set_xlabel(param_name)
    ax.set_ylabel("Loss")
    ax.set_title(f"Loss vs {param_name}")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig, ax


# ---------------------------------------------------------------------------
# Per-sample loss heatmap
# ---------------------------------------------------------------------------

def plot_per_sample_heatmap(
    comparison: ComparisonResult,
    figsize: Optional[Tuple[float, float]] = None,
) -> Tuple[matplotlib.figure.Figure, np.ndarray]:
    """Heatmap of per-sample losses for each variant.

    Creates one subplot per variant, showing the ``(batch, group)``
    per-sample loss values as a color-coded heatmap.

    Parameters
    ----------
    comparison : ComparisonResult
        Output of :func:`compare_variants`.
    figsize : (w, h), optional
        Figure size.  Defaults to ``(4 * n_variants, 4)``.

    Returns
    -------
    (fig, axes)
        Matplotlib figure and array of axes (one per variant).
    """
    names = sorted(comparison.results.keys())
    n = len(names)

    if n == 0:
        # No results — return an empty figure rather than crashing on
        # zero-size array min/max.
        if figsize is None:
            figsize = (6, 4)
        fig, ax = plt.subplots(figsize=figsize)
        ax.set_title("Per-Sample Loss Heatmap (no results)")
        ax.text(0.5, 0.5, "No variants to display",
                ha="center", va="center", transform=ax.transAxes)
        return fig, np.array([ax])

    if figsize is None:
        figsize = (max(4 * n, 6), 4)

    fig, axes = plt.subplots(1, n, figsize=figsize, squeeze=False)
    axes = axes[0]  # flatten to 1D

    # Determine global color scale for comparability
    all_vals = [comparison.results[name].per_sample for name in names]
    vmin = min(float(v.min()) for v in all_vals)
    vmax = max(float(v.max()) for v in all_vals)

    for ax, name in zip(axes, names):
        data = comparison.results[name].per_sample
        im = ax.imshow(data, aspect="auto", cmap="RdYlBu_r", vmin=vmin, vmax=vmax)
        ax.set_title(name, fontsize=10)
        ax.set_xlabel("Group")
        ax.set_ylabel("Batch")

    fig.colorbar(im, ax=axes.tolist(), label="Per-sample loss", shrink=0.8)
    fig.suptitle("Per-Sample Loss Heatmap", fontsize=13)
    fig.subplots_adjust(top=0.88, bottom=0.15)
    return fig, axes


# ---------------------------------------------------------------------------
# 2D parameter grid sweep heatmap
# ---------------------------------------------------------------------------

def plot_grid_sweep(
    grid_result: GridSweepResult,
    figsize: Optional[Tuple[float, float]] = None,
) -> Tuple[matplotlib.figure.Figure, np.ndarray]:
    """Heatmap of a 2D parameter sweep for each variant.

    Creates one subplot per variant, showing loss values across
    the grid of two swept parameters.

    Parameters
    ----------
    grid_result : GridSweepResult
        Output of :func:`grid_sweep`.
    figsize : (w, h), optional
        Figure size.  Defaults to ``(5 * n_variants, 4)``.

    Returns
    -------
    (fig, axes)
        Matplotlib figure and array of axes (one per variant).
    """
    names = sorted(grid_result.grids.keys())
    n = len(names)

    p1 = grid_result.param1_values
    p2 = grid_result.param2_values

    # Guard: empty parameter lists or empty grids — return a placeholder
    # figure instead of crashing on np.linspace(0, -1, ...).
    if n == 0 or len(p1) == 0 or len(p2) == 0:
        if figsize is None:
            figsize = (6, 4)
        fig, ax = plt.subplots(figsize=figsize)
        ax.set_title("Grid Sweep (no data)")
        ax.text(0.5, 0.5, "Empty parameter values or no variants",
                ha="center", va="center", transform=ax.transAxes)
        return fig, np.array([ax])

    if figsize is None:
        figsize = (max(5 * n, 6), 4)

    fig, axes = plt.subplots(1, n, figsize=figsize, squeeze=False)
    axes = axes[0]

    for ax, name in zip(axes, names):
        grid = grid_result.grids[name]
        im = ax.imshow(
            grid, aspect="auto", cmap="viridis",
            origin="lower",
        )
        # Show a subset of ticks to avoid crowding
        y_ticks = np.linspace(0, len(p1) - 1, min(len(p1), 6), dtype=int)
        x_ticks = np.linspace(0, len(p2) - 1, min(len(p2), 6), dtype=int)
        ax.set_yticks(y_ticks)
        ax.set_yticklabels([f"{p1[i]:.2f}" for i in y_ticks], fontsize=8)
        ax.set_xticks(x_ticks)
        ax.set_xticklabels([f"{p2[i]:.2f}" for i in x_ticks], fontsize=8)
        ax.set_ylabel(grid_result.param1_name)
        ax.set_xlabel(grid_result.param2_name)
        ax.set_title(name, fontsize=10)
        fig.colorbar(im, ax=ax, shrink=0.8)

    fig.suptitle(
        f"Grid Sweep: {grid_result.param1_name} vs {grid_result.param2_name}",
        fontsize=13,
    )
    fig.tight_layout()
    return fig, axes


# ---------------------------------------------------------------------------
# Sensitivity analysis heatmap
# ---------------------------------------------------------------------------

def plot_sensitivity(
    sensitivity: SensitivityResult,
    figsize: Optional[Tuple[float, float]] = None,
) -> Tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]:
    """Heatmap of parameter sensitivities across variants.

    Rows are variants, columns are parameters.  Cell values show the
    numerical derivative of loss with respect to that parameter.

    Parameters
    ----------
    sensitivity : SensitivityResult
        Output of :func:`~grpo_loss_lab.comparison.sensitivity_analysis`.
    figsize : (w, h), optional
        Figure size.

    Returns
    -------
    (fig, ax)
    """
    variants = sorted(sensitivity.sensitivities.keys())
    params = sensitivity.param_names

    if figsize is None:
        figsize = (max(3 * len(params), 6), max(0.5 * len(variants), 4))

    # Build the matrix
    matrix = np.zeros((len(variants), len(params)))
    for i, v in enumerate(variants):
        for j, p in enumerate(params):
            matrix[i, j] = sensitivity.sensitivities[v].get(p, 0.0)

    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(matrix, aspect="auto", cmap="RdBu_r")

    ax.set_xticks(range(len(params)))
    ax.set_xticklabels([f"d/d({p})" for p in params], fontsize=9, rotation=30, ha="right")
    ax.set_yticks(range(len(variants)))
    ax.set_yticklabels(variants, fontsize=9)

    # Annotate cells
    for i in range(len(variants)):
        for j in range(len(params)):
            val = matrix[i, j]
            color = "white" if abs(val) > (matrix.max() - matrix.min()) * 0.4 else "black"
            ax.text(j, i, f"{val:.4f}", ha="center", va="center",
                    fontsize=8, color=color)

    fig.colorbar(im, ax=ax, label="Sensitivity (dL/dp)", shrink=0.8)
    ax.set_title("Parameter Sensitivity Analysis", fontsize=13)
    fig.tight_layout()
    return fig, ax
