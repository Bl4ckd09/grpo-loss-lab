"""GRPO Loss Lab: Interactive library for comparing GRPO loss variants.

Implements, visualizes, and compares all major Group Relative Policy
Optimization (GRPO) loss variants including vanilla, clip-higher,
token-level vs sequence-level, GSPO, GMPO, CISPO, DAPO, and no-std-dev.
"""

from grpo_loss_lab.advantages import (
    compute_advantages,
    AdvantageMethod,
    AdvantageResult,
)
from grpo_loss_lab.losses import (
    grpo_loss,
    clip_higher_loss,
    token_level_loss,
    sequence_level_loss,
    no_std_loss,
    gspo_loss,
    gmpo_loss,
    cispo_loss,
    dapo_loss,
    LossResult,
    LOSS_REGISTRY,
)
from grpo_loss_lab.comparison import (
    compare_variants,
    sweep_parameter,
    grid_sweep,
    ComparisonResult,
    GridSweepResult,
)
from grpo_loss_lab.visualization import (
    plot_loss_landscape,
    plot_gradient_comparison,
    plot_advantage_distributions,
    plot_variant_comparison,
    plot_parameter_sweep,
    plot_per_sample_heatmap,
    plot_grid_sweep,
    VARIANT_COLORS,
)

__version__ = "0.1.0"

__all__ = [
    # Advantages
    "compute_advantages",
    "AdvantageMethod",
    "AdvantageResult",
    # Loss functions
    "grpo_loss",
    "clip_higher_loss",
    "token_level_loss",
    "sequence_level_loss",
    "no_std_loss",
    "gspo_loss",
    "gmpo_loss",
    "cispo_loss",
    "dapo_loss",
    "LossResult",
    "LOSS_REGISTRY",
    # Comparison
    "compare_variants",
    "sweep_parameter",
    "grid_sweep",
    "ComparisonResult",
    "GridSweepResult",
    # Visualization
    "plot_loss_landscape",
    "plot_gradient_comparison",
    "plot_advantage_distributions",
    "plot_variant_comparison",
    "plot_parameter_sweep",
    "plot_per_sample_heatmap",
    "plot_grid_sweep",
    "VARIANT_COLORS",
]
