"""Advantage computation methods for GRPO variants.

Each method computes per-response advantages from a group of rewards.
The group dimension is always the last axis.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass
from typing import Optional

import numpy as np

# Maximum total elements allowed in a single array to prevent memory exhaustion.
_MAX_ARRAY_ELEMENTS = 10_000_000


class AdvantageMethod(str, enum.Enum):
    """Supported advantage normalization strategies."""

    VANILLA = "vanilla"
    """(r - mean) / (std + eps) — standard GRPO normalization."""

    NO_STD = "no_std"
    """(r - mean) — subtract mean only, no std normalization."""

    RAW = "raw"
    """Use raw rewards directly (no baseline subtraction)."""

    MEDIAN = "median"
    """(r - median) / (MAD + eps) — robust median-based normalization."""

    RANK = "rank"
    """Rank-based advantages: normalized ranks in [-1, 1]."""

    RLOO = "rloo"
    """Leave-one-out baseline: each sample's baseline is the mean of all
    *other* samples in the group, with optional std normalization."""


@dataclass(frozen=True)
class AdvantageResult:
    """Result of advantage computation."""

    advantages: np.ndarray
    """Computed advantages, same shape as input rewards."""

    method: AdvantageMethod
    """Method used to compute advantages."""

    baseline: np.ndarray
    """Baseline value subtracted (mean, median, or zeros)."""

    scale: np.ndarray
    """Scale factor used (std, MAD, or ones)."""


def compute_advantages(
    rewards: np.ndarray,
    method: str | AdvantageMethod = AdvantageMethod.VANILLA,
    eps: float = 1e-8,
) -> AdvantageResult:
    """Compute group-relative advantages from rewards.

    Parameters
    ----------
    rewards : np.ndarray
        Reward values with shape ``(..., group_size)``.
        The last axis is the group dimension over which advantages
        are computed.
    method : str or AdvantageMethod
        Normalization strategy. See :class:`AdvantageMethod`.
    eps : float
        Small constant for numerical stability in division.

    Returns
    -------
    AdvantageResult
        Computed advantages and intermediate values.

    Raises
    ------
    ValueError
        If rewards has fewer than 2 elements in the group dimension
        or method is unknown.
    """
    # --- Input validation ---
    if isinstance(rewards, np.ndarray) and rewards.dtype == object:
        raise TypeError(
            "rewards: object-dtype arrays are not supported. "
            "Input must be a numeric array."
        )
    try:
        rewards = np.asarray(rewards, dtype=np.float64)
    except (ValueError, TypeError) as exc:
        raise TypeError(
            f"rewards: could not convert input to float64 array. "
            f"Ensure the input is numeric. Original error: {exc}"
        ) from exc

    if rewards.size > _MAX_ARRAY_ELEMENTS:
        raise ValueError(
            f"rewards: array has {rewards.size:,} elements, "
            f"exceeding the safety limit of {_MAX_ARRAY_ELEMENTS:,}. "
            f"This limit prevents memory exhaustion from unbounded inputs."
        )

    if not np.all(np.isfinite(rewards)):
        n_nan = int(np.sum(np.isnan(rewards)))
        n_inf = int(np.sum(np.isinf(rewards)))
        raise ValueError(
            f"rewards: array contains non-finite values "
            f"({n_nan} NaN, {n_inf} Inf). "
            f"All inputs must be finite."
        )

    method = AdvantageMethod(method)

    if rewards.shape[-1] < 2:
        raise ValueError(
            f"Group size must be >= 2, got {rewards.shape[-1]}. "
            "GRPO requires multiple responses per prompt."
        )

    if method == AdvantageMethod.VANILLA:
        baseline = np.mean(rewards, axis=-1, keepdims=True)
        scale = np.std(rewards, axis=-1, keepdims=True) + eps
        advantages = (rewards - baseline) / scale

    elif method == AdvantageMethod.NO_STD:
        baseline = np.mean(rewards, axis=-1, keepdims=True)
        scale = np.ones_like(baseline)
        advantages = rewards - baseline

    elif method == AdvantageMethod.RAW:
        baseline = np.zeros(rewards.shape[:-1] + (1,), dtype=rewards.dtype)
        scale = np.ones_like(baseline)
        advantages = rewards.copy()

    elif method == AdvantageMethod.MEDIAN:
        baseline = np.median(rewards, axis=-1, keepdims=True)
        # Median absolute deviation
        mad = np.median(np.abs(rewards - baseline), axis=-1, keepdims=True) + eps
        scale = mad
        advantages = (rewards - baseline) / mad

    elif method == AdvantageMethod.RANK:
        # Rank-based: convert to ranks and normalize to [-1, 1]
        group_size = rewards.shape[-1]
        # argsort twice gives ranks (0-indexed)
        ranks = np.argsort(np.argsort(rewards, axis=-1), axis=-1).astype(np.float64)
        # Normalize to [-1, 1]
        advantages = 2.0 * ranks / (group_size - 1) - 1.0
        baseline = np.zeros(rewards.shape[:-1] + (1,), dtype=rewards.dtype)
        scale = np.ones(rewards.shape[:-1] + (1,), dtype=rewards.dtype)

    elif method == AdvantageMethod.RLOO:
        # Leave-one-out baseline: for each sample i, the baseline is the
        # mean of all *other* samples in the group.
        #
        # Efficient formula: LOO_mean_i = (sum_all - r_i) / (G - 1)
        # where G = group_size.
        group_size = rewards.shape[-1]
        group_sum = np.sum(rewards, axis=-1, keepdims=True)  # (..., 1)
        loo_baseline = (group_sum - rewards) / (group_size - 1)  # (..., group)

        # Center using the per-sample LOO baseline.  Each sample is
        # compared against the mean of the *other* samples, which gives
        # centered_i = G/(G-1) * (r_i - mean).  This amplification
        # relative to vanilla is intentional and represents the reduced
        # baseline bias of LOO.
        centered = rewards - loo_baseline

        # Normalize by the std of the *original rewards* (not the
        # centered values).  Using std(centered) would cancel the
        # G/(G-1) factor and collapse RLOO back to vanilla.
        scale_val = np.std(rewards, axis=-1, keepdims=True) + eps
        advantages = centered / scale_val

        # Store the mean of the LOO baselines as a summary.
        baseline = np.mean(loo_baseline, axis=-1, keepdims=True)
        scale = scale_val

    else:
        raise ValueError(f"Unknown advantage method: {method}")

    return AdvantageResult(
        advantages=advantages,
        method=method,
        baseline=np.squeeze(baseline, axis=-1),
        scale=np.squeeze(scale, axis=-1),
    )
