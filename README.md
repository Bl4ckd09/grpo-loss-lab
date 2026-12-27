# GRPO Loss Lab

Interactive Python library and web dashboard for implementing, visualizing, and comparing all major Group Relative Policy Optimization (GRPO) loss variants.

## Overview

GRPO Loss Lab provides a unified framework for studying the loss functions used in GRPO-style reinforcement learning from human feedback (RLHF). It implements 11 loss variants with consistent APIs, 6 advantage normalization methods, side-by-side comparison utilities, parameter sensitivity analysis, matplotlib visualizations, and an interactive Streamlit dashboard.

## Supported Loss Variants

| Variant | Function | Description |
|---|---|---|
| **Vanilla GRPO** | `grpo_loss` | Standard GRPO with symmetric PPO clipping (DeepSeek-R1 style) |
| **Clip-Higher** | `clip_higher_loss` | Asymmetric clipping — wider upper bound for positive advantages |
| **Token-Level** | `token_level_loss` | Per-token importance ratios with sequence-level advantages |
| **Sequence-Level** | `sequence_level_loss` | Aggregated log-ratios over the full sequence |
| **No-Std** | `no_std_loss` | Mean-subtracted advantages without std normalization |
| **GMPO** | `gmpo_loss` | Group Median Policy Optimization — median baseline with MAD scaling |
| **GSPO** | `gspo_loss` | Group-Sampled Preference Optimization — pairwise log-sigmoid loss |
| **CISPO** | `cispo_loss` | Contrastive In-Sample Policy Optimization — InfoNCE-style contrastive loss |
| **DAPO** | `dapo_loss` | Dynamic Adaptive Policy Optimization — clip-higher + no-std, no KL penalty |
| **Dr. GRPO** | `dr_grpo_loss` | Dynamic Regularized GRPO — adaptive KL coefficient that scales with actual vs target KL |
| **REBEL** | `rebel_loss` | Regret-based loss — squared difference `(log_ratio - A/β)²` for conservative updates |

## Installation

Run these commands from the repository root.

```bash
# Core library (numpy + matplotlib)
python -m pip install .

# With interactive dashboard
python -m pip install ".[dashboard]"

# Development install
python -m pip install -e ".[dev,dashboard]"
```

**Requirements:** Python >= 3.9, NumPy >= 1.22, Matplotlib >= 3.5

## Quick Start

### Compare loss variants on synthetic data

```python
import numpy as np
from grpo_loss_lab import compare_variants

rng = np.random.default_rng(42)
log_ratios = rng.normal(0, 0.3, (8, 4))   # (batch=8, group=4)
rewards = rng.normal(0, 1.0, (8, 4))

result = compare_variants(log_ratios, rewards)
print(result.summary())
```

Output:
```
Variant              Loss     Mean Adv      Mean KL
----------------------------------------------------------
vanilla_grpo         0.012345     0.000000     0.045678
clip_higher          0.011234     0.000000     0.045678
no_std               0.023456    -0.001234     0.045678
gmpo                 0.015678     0.002345     0.045678
gspo                 0.456789          nan          nan
cispo                0.678901          nan          nan
```

### Use individual loss functions

```python
from grpo_loss_lab import grpo_loss, clip_higher_loss

result = grpo_loss(
    log_ratios, rewards,
    clip_eps=0.2,
    kl_coeff=0.01,
    advantage_method="vanilla",
)
print(f"Loss: {result.loss:.6f}")
print(f"Clipped fraction: {result.metadata['clipped_fraction']:.2%}")
print(f"Mean KL: {result.metadata['mean_kl']:.6f}")
```

### Compute advantages separately

```python
from grpo_loss_lab import compute_advantages, AdvantageMethod

result = compute_advantages(rewards, method=AdvantageMethod.MEDIAN)
print(f"Advantages shape: {result.advantages.shape}")
print(f"Baseline (median): {result.baseline}")
print(f"Scale (MAD): {result.scale}")
```

### Sweep a parameter

```python
from grpo_loss_lab import sweep_parameter

losses = sweep_parameter(
    log_ratios, rewards,
    param_name="clip_eps",
    param_values=[0.05, 0.1, 0.15, 0.2, 0.25, 0.3],
    variants=["vanilla_grpo", "no_std", "gmpo"],
)
# losses["vanilla_grpo"] → [0.01, 0.012, ...]
```

### 2D parameter grid sweep

```python
from grpo_loss_lab import grid_sweep

grid = grid_sweep(
    log_ratios, rewards,
    param1_name="clip_eps",
    param1_values=[0.1, 0.2, 0.3],
    param2_name="kl_coeff",
    param2_values=[0.0, 0.05, 0.1],
    variants=["vanilla_grpo", "no_std"],
)
# grid.grids["vanilla_grpo"] → 2D array of shape (3, 3)
```

### Export and restore results

```python
import json

# LossResult, ComparisonResult, and GridSweepResult support round-trip serialization
result = grpo_loss(log_ratios, rewards)
data = result.to_dict()  # {"loss": ..., "per_sample": [...], "metadata": {...}, ...}
restored = LossResult.from_dict(data)  # Restore from dict

# JSON round-trip
comparison = compare_variants(log_ratios, rewards)
json_str = json.dumps(comparison.to_dict())
restored = ComparisonResult.from_dict(json.loads(json_str))

# Grid sweep serialization
grid = grid_sweep(log_ratios, rewards, "clip_eps", [0.1, 0.2], "kl_coeff", [0.0, 0.1])
restored_grid = GridSweepResult.from_dict(grid.to_dict())
```

## Visualization

All plot functions return `(fig, ax)` tuples for further customization.

```python
from grpo_loss_lab import (
    plot_loss_landscape,
    plot_gradient_comparison,
    plot_advantage_distributions,
    plot_variant_comparison,
    plot_parameter_sweep,
    plot_per_sample_heatmap,
    plot_grid_sweep,
    plot_sensitivity,
    grid_sweep,
    sensitivity_analysis,
)

# Loss as a function of log-ratio for fixed advantage values
fig, axes = plot_loss_landscape(
    advantages=[-1.0, -0.5, 0.0, 0.5, 1.0],
    variants=["vanilla_grpo", "clip_higher", "no_std"],
)

# Numerical gradient comparison
fig, ax = plot_gradient_comparison(log_ratios, rewards)

# Advantage normalization distributions
fig, axes = plot_advantage_distributions(rewards)

# Bar chart from comparison results
result = compare_variants(log_ratios, rewards)
fig, ax = plot_variant_comparison(result)

# Per-sample loss heatmap
fig, axes = plot_per_sample_heatmap(result)

# Parameter sweep visualization
fig, ax = plot_parameter_sweep(
    log_ratios, rewards,
    "clip_eps", [0.05, 0.1, 0.15, 0.2, 0.25, 0.3],
)

# 2D parameter grid sweep heatmap
grid = grid_sweep(log_ratios, rewards, "clip_eps", [0.1, 0.2, 0.3],
                  "kl_coeff", [0.0, 0.05, 0.1])
fig, axes = plot_grid_sweep(grid)
```

### Sensitivity analysis

```python
# Parameter sensitivity heatmap
sens = sensitivity_analysis(log_ratios, rewards)
fig, ax = plot_sensitivity(sens)
print(sens.summary())
```

## Interactive Dashboard

Launch the Streamlit dashboard for interactive exploration:

```bash
# Via CLI entry point
grpo-dashboard

# Or directly
streamlit run grpo_loss_lab/dashboard.py
```

The dashboard provides:
- **Sidebar controls** for batch size, group size, clipping epsilon, KL coefficient, reward distribution, and advantage method
- **Loss comparison** bar chart and summary table
- **Loss landscape** plots showing loss vs log-ratio for different advantage values
- **Gradient comparison** showing numerical gradients across variants
- **Advantage distributions** histograms for different normalization methods
- **Parameter sweeps** with tabs for clip ε, KL coefficient, and GSPO/CISPO β
- **Per-sample loss heatmap** showing (batch, group) loss matrices for each variant
- **2D parameter grid sweep** heatmap showing clip ε × KL coefficient interaction
- **Token-level vs sequence-level** comparison with configurable sequence length and padding
- **Raw data** expander for inspecting generated rewards, log-ratios, and advantages

## API Reference

### Loss Functions

All loss functions accept:
- `log_ratios`: NumPy array of log importance ratios `log π_θ(a|s) - log π_ref(a|s)`
- `rewards`: NumPy array of per-response rewards
- Return: `LossResult` dataclass with `.loss`, `.per_sample`, `.metadata`, `.variant`

```python
# Standard GRPO
grpo_loss(log_ratios, rewards, clip_eps=0.2, kl_coeff=0.0,
          advantage_method="vanilla", advantages=None)

# Asymmetric clipping
clip_higher_loss(log_ratios, rewards, clip_eps_lo=0.2, clip_eps_hi=0.28,
                 kl_coeff=0.0, advantage_method="vanilla")

# Token-level (3D log_ratios required)
token_level_loss(log_ratios_3d, rewards, mask=None, clip_eps=0.2, kl_coeff=0.0)

# Sequence-level (2D or 3D log_ratios)
sequence_level_loss(log_ratios, rewards, mask=None, clip_eps=0.2, kl_coeff=0.0)

# No std normalization
no_std_loss(log_ratios, rewards, clip_eps=0.2, kl_coeff=0.0)

# Median-based (GMPO)
gmpo_loss(log_ratios, rewards, clip_eps=0.2, kl_coeff=0.0)

# Pairwise preference (GSPO)
gspo_loss(log_ratios, rewards, beta=1.0)

# Contrastive (CISPO)
cispo_loss(log_ratios, rewards, beta=1.0, margin=0.0)

# Dynamic Adaptive (DAPO)
dapo_loss(log_ratios, rewards, clip_eps_lo=0.2, clip_eps_hi=0.28,
          advantage_method="no_std")

# Dynamic Regularized (Dr. GRPO)
dr_grpo_loss(log_ratios, rewards, clip_eps=0.2, kl_coeff=0.1,
             kl_target=0.01, kl_horizon=2.0, advantage_method="vanilla")

# Regret-based (REBEL)
rebel_loss(log_ratios, rewards, beta=1.0, advantage_method="vanilla")
```

### Advantage Methods

```python
from grpo_loss_lab import AdvantageMethod

AdvantageMethod.VANILLA   # (r - mean) / (std + eps)
AdvantageMethod.NO_STD    # (r - mean)
AdvantageMethod.RAW       # r (no baseline)
AdvantageMethod.MEDIAN    # (r - median) / (MAD + eps)
AdvantageMethod.RANK      # normalized ranks in [-1, 1]
AdvantageMethod.RLOO      # leave-one-out baseline: (r - mean_others) / (std + eps)
```

### Loss Registry

```python
from grpo_loss_lab import LOSS_REGISTRY

# Iterate over all registered loss functions
for name, fn in LOSS_REGISTRY.items():
    result = fn(log_ratios, rewards, **appropriate_kwargs)
```

## Shape Conventions

| Input | Shape | Description |
|---|---|---|
| `log_ratios` (2D) | `(batch, group)` | Per-response log importance ratios |
| `log_ratios` (3D) | `(batch, group, seq_len)` | Per-token log importance ratios |
| `rewards` | `(batch, group)` | Per-response reward values |
| `mask` | `(batch, group, seq_len)` | Token mask (1=valid, 0=padding) |
| `advantages` | `(batch, group)` | Pre-computed advantage values |

## Security

GRPO Loss Lab validates all inputs at the boundary of every public function:

| Check | Where | Purpose |
|---|---|---|
| **Object-dtype rejection** | All loss / advantage functions | Prevents non-numeric payloads from reaching NumPy operations |
| **NaN / Inf detection** | All loss / advantage functions | Ensures computation inputs are finite; reports counts in error message |
| **Array size cap** | All loss / advantage / comparison functions | Limits total element count (default 10 M ≈ 80 MB at float64) to prevent memory exhaustion |
| **Shape validation** | All loss functions | Rejects wrong-dimensionality or mismatched inputs |
| **Group size ≥ 2** | All 2D loss functions | GRPO requires multiple responses per prompt |

### Dashboard

The Streamlit dashboard (`grpo_loss_lab/dashboard.py`) is designed to be safe by construction:

- **No user-uploaded data** — all arrays are generated internally via `numpy.random.default_rng`.
- **No `eval()` / `exec()` / `pickle`** — the entire codebase is audited and tested for these patterns (see `tests/test_security.py`).
- **Bounded widgets** — every Streamlit control (sliders, selectboxes, number inputs) has fixed min/max bounds; there is no free-form text input that flows into computation.
- **Safe display** — `st.write()` renders NumPy arrays as tables; no raw HTML injection is possible.

## Development

```bash
# Clone and install in development mode
git clone https://github.com/Bl4ckd09/grpo-loss-lab
cd grpo-loss-lab
pip install -e ".[dev,dashboard]"

# Run tests
pytest

# Run tests with coverage
pytest --cov=grpo_loss_lab --cov-report=term-missing
```

## License

[MIT](LICENSE)
