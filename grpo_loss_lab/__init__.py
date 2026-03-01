"""GRPO Loss Lab: Interactive library for comparing GRPO loss variants.

Implements, visualizes, and compares all major Group Relative Policy
Optimization (GRPO) loss variants including vanilla, clip-higher,
token-level vs sequence-level, GSPO, GMPO, CISPO, and no-std-dev.
"""

from grpo_loss_lab.advantages import (
    compute_advantages,
    AdvantageMethod,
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
    LossResult,
    LOSS_REGISTRY,
)
from grpo_loss_lab.comparison import compare_variants, ComparisonResult
from grpo_loss_lab.visualization import (
    plot_loss_landscape,
    plot_gradient_comparison,
    plot_advantage_distributions,
    plot_variant_comparison,
)

__version__ = "0.1.0"

__all__ = [
    # Advantages
    "compute_advantages",
    "AdvantageMethod",
    # Loss functions
    "grpo_loss",
    "clip_higher_loss",
    "token_level_loss",
    "sequence_level_loss",
    "no_std_loss",
    "gspo_loss",
    "gmpo_loss",
    "cispo_loss",
    "LossResult",
    "LOSS_REGISTRY",
    # Comparison
    "compare_variants",
    "ComparisonResult",
    # Visualization
    "plot_loss_landscape",
    "plot_gradient_comparison",
    "plot_advantage_distributions",
    "plot_variant_comparison",
]
