"""GRPO Loss Lab: Interactive library for comparing GRPO loss variants.

Implements, visualizes, and compares all major Group Relative Policy
Optimization (GRPO) loss variants including vanilla, clip-higher,
token-level vs sequence-level, GSPO, GMPO, CISPO, DAPO, Dr. GRPO,
REBEL, and no-std-dev.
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
    dr_grpo_loss,
    rebel_loss,
    LossResult,
    LOSS_REGISTRY,
    list_variants,
)
from grpo_loss_lab.comparison import (
    compare_variants,
    sweep_parameter,
    grid_sweep,
    sensitivity_analysis,
    ComparisonResult,
    GridSweepResult,
    SensitivityResult,
)
from grpo_loss_lab.visualization import (
    plot_loss_landscape,
    plot_gradient_comparison,
    plot_advantage_distributions,
    plot_variant_comparison,
    plot_parameter_sweep,
    plot_per_sample_heatmap,
    plot_grid_sweep,
    plot_sensitivity,
    VARIANT_COLORS,
)
from grpo_loss_lab.export import (
    save_comparison_json,
    load_comparison_json,
    save_grid_sweep_json,
    load_grid_sweep_json,
    save_loss_result_json,
    load_loss_result_json,
    comparison_to_csv,
    load_comparison_csv,
    sweep_to_csv,
    load_sweep_csv,
)

__version__ = "0.2.0"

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
    "dr_grpo_loss",
    "rebel_loss",
    "LossResult",
    "LOSS_REGISTRY",
    "list_variants",
    # Comparison
    "compare_variants",
    "sweep_parameter",
    "grid_sweep",
    "sensitivity_analysis",
    "ComparisonResult",
    "GridSweepResult",
    "SensitivityResult",
    # Visualization
    "plot_loss_landscape",
    "plot_gradient_comparison",
    "plot_advantage_distributions",
    "plot_variant_comparison",
    "plot_parameter_sweep",
    "plot_per_sample_heatmap",
    "plot_grid_sweep",
    "plot_sensitivity",
    "VARIANT_COLORS",
    # Export
    "save_comparison_json",
    "load_comparison_json",
    "save_grid_sweep_json",
    "load_grid_sweep_json",
    "save_loss_result_json",
    "load_loss_result_json",
    "comparison_to_csv",
    "load_comparison_csv",
    "sweep_to_csv",
    "load_sweep_csv",
]
