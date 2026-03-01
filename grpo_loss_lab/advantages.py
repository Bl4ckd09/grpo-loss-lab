"""Advantage computation methods for GRPO variants.

Each method computes per-response advantages from a group of rewards.
The group dimension is always the last axis.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass
from typing import Optional

import numpy as np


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
    rewards = np.asarray(rewards, dtype=np.float64)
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

    else:
        raise ValueError(f"Unknown advantage method: {method}")

    return AdvantageResult(
        advantages=advantages,
        method=method,
        baseline=np.squeeze(baseline, axis=-1),
        scale=np.squeeze(scale, axis=-1),
    )
