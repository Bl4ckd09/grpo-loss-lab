"""GRPO loss function variants.

All loss functions operate on numpy arrays and return :class:`LossResult`
objects containing the scalar loss, per-sample losses, and metadata.

Convention: losses are returned as *minimization* targets (lower is better).
The policy-gradient surrogate terms are negated so that minimizing the loss
maximizes expected reward.

Shapes
------
- ``log_ratios``: ``(batch, group_size)`` or ``(batch, group_size, seq_len)``
  Log importance ratios  ``log π_θ(a|s) - log π_ref(a|s)``.
- ``advantages``: ``(batch, group_size)``  Pre-computed advantages.
- ``mask``: ``(batch, group_size, seq_len)``  Token-level mask (1 = valid, 0 = pad).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, Optional

import numpy as np

from grpo_loss_lab.advantages import AdvantageMethod, compute_advantages


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class LossResult:
    """Container for loss computation results."""

    loss: float
    """Scalar loss value (minimization target)."""

    per_sample: np.ndarray
    """Per-sample (batch, group) loss values before reduction."""

    metadata: Dict[str, object] = field(default_factory=dict)
    """Extra diagnostics: clipped fraction, KL estimate, etc."""

    variant: str = ""
    """Name of the loss variant that produced this result."""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _clip_ratio(log_ratios: np.ndarray, clip_eps: float) -> np.ndarray:
    """Clip the importance ratio in log-space equivalent.

    Returns the *clipped surrogate term* (clipped_ratio * advantage is not
    applied here; only the ratio itself is clipped).
    """
    ratios = np.exp(log_ratios)
    return np.clip(ratios, 1.0 - clip_eps, 1.0 + clip_eps)


def _ppo_clip_objective(
    log_ratios: np.ndarray,
    advantages: np.ndarray,
    clip_lo: float,
    clip_hi: float,
) -> np.ndarray:
    """Compute the clipped surrogate objective (per-element).

    Returns the *negative* surrogate (minimization target).
    """
    ratios = np.exp(log_ratios)
    clipped = np.clip(ratios, 1.0 - clip_lo, 1.0 + clip_hi)
    surr1 = ratios * advantages
    surr2 = clipped * advantages
    # Take the pessimistic (min) estimate, then negate for minimization
    return -np.minimum(surr1, surr2)


def _approx_kl(log_ratios: np.ndarray) -> np.ndarray:
    """Approximate KL divergence: KL ≈ (ratio - 1) - log_ratio."""
    ratios = np.exp(log_ratios)
    return ratios - 1.0 - log_ratios


# ---------------------------------------------------------------------------
# Loss variants
# ---------------------------------------------------------------------------

def grpo_loss(
    log_ratios: np.ndarray,
    rewards: np.ndarray,
    *,
    clip_eps: float = 0.2,
    kl_coeff: float = 0.0,
    advantage_method: str = "vanilla",
    advantages: Optional[np.ndarray] = None,
    eps: float = 1e-8,
) -> LossResult:
    """Vanilla GRPO loss (DeepSeek-R1 style).

    L = -E[min(ρ·A, clip(ρ, 1-ε, 1+ε)·A)] + β·KL

    Parameters
    ----------
    log_ratios : (batch, group) array
        Log importance ratios.
    rewards : (batch, group) array
        Per-response rewards.
    clip_eps : float
        Symmetric clipping epsilon.
    kl_coeff : float
        KL penalty coefficient β.
    advantage_method : str
        Advantage normalization method (default ``"vanilla"``).
    advantages : array, optional
        Pre-computed advantages. If given, ``rewards`` and
        ``advantage_method`` are ignored for advantage computation.
    eps : float
        Numerical stability constant.
    """
    log_ratios = np.asarray(log_ratios, dtype=np.float64)
    rewards = np.asarray(rewards, dtype=np.float64)

    if advantages is None:
        adv = compute_advantages(rewards, method=advantage_method, eps=eps).advantages
    else:
        adv = np.asarray(advantages, dtype=np.float64)

    per_sample = _ppo_clip_objective(log_ratios, adv, clip_eps, clip_eps)

    if kl_coeff > 0:
        kl = _approx_kl(log_ratios)
        per_sample = per_sample + kl_coeff * kl

    clipped_frac = float(
        np.mean(np.abs(np.exp(log_ratios) - 1.0) > clip_eps)
    )

    return LossResult(
        loss=float(np.mean(per_sample)),
        per_sample=per_sample,
        metadata={
            "clipped_fraction": clipped_frac,
            "mean_kl": float(np.mean(_approx_kl(log_ratios))),
            "mean_advantage": float(np.mean(adv)),
        },
        variant="vanilla_grpo",
    )


def clip_higher_loss(
    log_ratios: np.ndarray,
    rewards: np.ndarray,
    *,
    clip_eps_lo: float = 0.2,
    clip_eps_hi: float = 0.28,
    kl_coeff: float = 0.0,
    advantage_method: str = "vanilla",
    advantages: Optional[np.ndarray] = None,
    eps: float = 1e-8,
) -> LossResult:
    """Clip-higher GRPO variant with asymmetric clipping.

    When advantages are positive, use a *wider* upper clip bound
    ``1 + clip_eps_hi`` to allow more aggressive policy updates toward
    high-reward responses.  When negative, use the standard bound.

    L = -E[min(ρ·A, clip(ρ, 1-ε_lo, 1+ε_hi)·A)]
    where ε_hi is larger when A > 0.
    """
    log_ratios = np.asarray(log_ratios, dtype=np.float64)
    rewards = np.asarray(rewards, dtype=np.float64)

    if advantages is None:
        adv = compute_advantages(rewards, method=advantage_method, eps=eps).advantages
    else:
        adv = np.asarray(advantages, dtype=np.float64)

    ratios = np.exp(log_ratios)

    # Asymmetric clipping: wider upper bound for positive advantages
    hi_bound = np.where(adv > 0, 1.0 + clip_eps_hi, 1.0 + clip_eps_lo)
    lo_bound = np.where(adv > 0, 1.0 - clip_eps_lo, 1.0 - clip_eps_lo)

    clipped = np.clip(ratios, lo_bound, hi_bound)
    surr1 = ratios * adv
    surr2 = clipped * adv
    per_sample = -np.minimum(surr1, surr2)

    if kl_coeff > 0:
        per_sample = per_sample + kl_coeff * _approx_kl(log_ratios)

    return LossResult(
        loss=float(np.mean(per_sample)),
        per_sample=per_sample,
        metadata={
            "clip_eps_lo": clip_eps_lo,
            "clip_eps_hi": clip_eps_hi,
            "mean_kl": float(np.mean(_approx_kl(log_ratios))),
            "mean_advantage": float(np.mean(adv)),
        },
        variant="clip_higher",
    )


def token_level_loss(
    log_ratios: np.ndarray,
    rewards: np.ndarray,
    *,
    mask: Optional[np.ndarray] = None,
    clip_eps: float = 0.2,
    kl_coeff: float = 0.0,
    advantage_method: str = "vanilla",
    advantages: Optional[np.ndarray] = None,
    eps: float = 1e-8,
) -> LossResult:
    """Token-level GRPO: per-token ratio with sequence-level advantages.

    Parameters
    ----------
    log_ratios : (batch, group, seq_len) array
        Per-token log importance ratios.
    rewards : (batch, group) array
        Per-response rewards.
    mask : (batch, group, seq_len) array, optional
        Token mask (1=valid). If None, all tokens are valid.
    """
    log_ratios = np.asarray(log_ratios, dtype=np.float64)
    rewards = np.asarray(rewards, dtype=np.float64)

    if log_ratios.ndim != 3:
        raise ValueError(
            f"token_level_loss expects 3D log_ratios (batch, group, seq_len), "
            f"got shape {log_ratios.shape}"
        )

    batch, group, seq_len = log_ratios.shape

    if mask is None:
        mask = np.ones_like(log_ratios)
    else:
        mask = np.asarray(mask, dtype=np.float64)

    if advantages is None:
        adv = compute_advantages(rewards, method=advantage_method, eps=eps).advantages
    else:
        adv = np.asarray(advantages, dtype=np.float64)

    # Expand advantages to token level: (batch, group, 1)
    adv_expanded = adv[..., np.newaxis]

    # Per-token clipped surrogate
    ratios = np.exp(log_ratios)
    clipped = np.clip(ratios, 1.0 - clip_eps, 1.0 + clip_eps)
    surr1 = ratios * adv_expanded
    surr2 = clipped * adv_expanded
    token_losses = -np.minimum(surr1, surr2)

    if kl_coeff > 0:
        token_losses = token_losses + kl_coeff * _approx_kl(log_ratios)

    # Masked mean over tokens
    token_losses = token_losses * mask
    # Per-response loss: mean over valid tokens
    valid_counts = np.sum(mask, axis=-1, keepdims=True).clip(min=1.0)
    per_response = np.sum(token_losses, axis=-1) / np.squeeze(valid_counts, axis=-1)

    return LossResult(
        loss=float(np.mean(per_response)),
        per_sample=per_response,
        metadata={
            "mean_tokens_per_response": float(np.mean(valid_counts)),
            "mean_kl": float(np.mean(_approx_kl(log_ratios) * mask)),
            "mean_advantage": float(np.mean(adv)),
        },
        variant="token_level",
    )


def sequence_level_loss(
    log_ratios: np.ndarray,
    rewards: np.ndarray,
    *,
    mask: Optional[np.ndarray] = None,
    clip_eps: float = 0.2,
    kl_coeff: float = 0.0,
    advantage_method: str = "vanilla",
    advantages: Optional[np.ndarray] = None,
    eps: float = 1e-8,
) -> LossResult:
    """Sequence-level GRPO: aggregate ratio over the whole sequence.

    The log-ratio is summed across tokens to produce a single
    importance ratio per response:  ρ = exp(Σ_t log_ratio_t).

    Parameters
    ----------
    log_ratios : (batch, group, seq_len) or (batch, group) array
        If 3D, token-level log ratios are summed over the last axis.
        If 2D, treated as pre-aggregated sequence-level log ratios.
    rewards : (batch, group) array
        Per-response rewards.
    mask : (batch, group, seq_len) array, optional
        Token mask for 3D inputs.
    """
    log_ratios = np.asarray(log_ratios, dtype=np.float64)
    rewards = np.asarray(rewards, dtype=np.float64)

    if log_ratios.ndim == 3:
        if mask is None:
            mask = np.ones_like(log_ratios)
        else:
            mask = np.asarray(mask, dtype=np.float64)
        # Sum log-ratios over tokens to get sequence-level log-ratio
        seq_log_ratios = np.sum(log_ratios * mask, axis=-1)
    elif log_ratios.ndim == 2:
        seq_log_ratios = log_ratios
    else:
        raise ValueError(
            f"sequence_level_loss expects 2D or 3D log_ratios, "
            f"got shape {log_ratios.shape}"
        )

    if advantages is None:
        adv = compute_advantages(rewards, method=advantage_method, eps=eps).advantages
    else:
        adv = np.asarray(advantages, dtype=np.float64)

    per_sample = _ppo_clip_objective(seq_log_ratios, adv, clip_eps, clip_eps)

    if kl_coeff > 0:
        per_sample = per_sample + kl_coeff * _approx_kl(seq_log_ratios)

    return LossResult(
        loss=float(np.mean(per_sample)),
        per_sample=per_sample,
        metadata={
            "mean_seq_log_ratio": float(np.mean(seq_log_ratios)),
            "mean_advantage": float(np.mean(adv)),
        },
        variant="sequence_level",
    )


def no_std_loss(
    log_ratios: np.ndarray,
    rewards: np.ndarray,
    *,
    clip_eps: float = 0.2,
    kl_coeff: float = 0.0,
    advantages: Optional[np.ndarray] = None,
    eps: float = 1e-8,
) -> LossResult:
    """GRPO without standard-deviation normalization.

    Advantages are ``r_i - mean(r)`` instead of ``(r_i - mean(r)) / std(r)``.
    This avoids the instability caused by near-zero std (e.g. when all
    responses receive similar rewards).
    """
    return _grpo_with_method(
        log_ratios, rewards,
        clip_eps=clip_eps, kl_coeff=kl_coeff,
        advantage_method="no_std", advantages=advantages, eps=eps,
        variant_name="no_std",
    )


def gspo_loss(
    log_ratios: np.ndarray,
    rewards: np.ndarray,
    *,
    beta: float = 1.0,
    advantage_method: str = "vanilla",
    advantages: Optional[np.ndarray] = None,
    eps: float = 1e-8,
) -> LossResult:
    """Group-Sampled Preference Optimization (GSPO).

    Instead of the clipped surrogate, GSPO uses a pairwise log-sigmoid
    loss over all (winner, loser) pairs within each group:

    L = -Σ_{i,j: r_i > r_j} log σ(β · (log_ratio_i - log_ratio_j))

    This connects GRPO to DPO-style preference optimization.

    Parameters
    ----------
    log_ratios : (batch, group) array
    rewards : (batch, group) array
    beta : float
        Temperature for the sigmoid. Higher β → sharper preference.
    """
    log_ratios = np.asarray(log_ratios, dtype=np.float64)
    rewards = np.asarray(rewards, dtype=np.float64)

    batch, group = log_ratios.shape

    total_loss = np.zeros((batch,), dtype=np.float64)
    pair_count = 0

    # All pairwise comparisons within each group
    for i in range(group):
        for j in range(group):
            if i == j:
                continue
            # Mask: i is preferred over j
            preferred = (rewards[:, i] > rewards[:, j]).astype(np.float64)
            diff = beta * (log_ratios[:, i] - log_ratios[:, j])
            # Log-sigmoid = -log(1 + exp(-x))
            log_sig = -np.logaddexp(0.0, -diff)
            total_loss -= preferred * log_sig
            pair_count += 1

    # Normalize by number of pairs
    if pair_count > 0:
        total_loss /= pair_count

    # Create per-sample array matching (batch, group) shape for consistency
    per_sample = np.broadcast_to(total_loss[:, np.newaxis], (batch, group)).copy()

    return LossResult(
        loss=float(np.mean(total_loss)),
        per_sample=per_sample,
        metadata={
            "beta": beta,
            "num_pairs_per_group": pair_count,
        },
        variant="gspo",
    )


def gmpo_loss(
    log_ratios: np.ndarray,
    rewards: np.ndarray,
    *,
    clip_eps: float = 0.2,
    kl_coeff: float = 0.0,
    advantages: Optional[np.ndarray] = None,
    eps: float = 1e-8,
) -> LossResult:
    """Group Median Policy Optimization (GMPO).

    Uses median as the baseline and MAD (median absolute deviation)
    for normalization, making advantage estimates robust to outlier
    rewards within the group.

    A_i = (r_i - median(r)) / (MAD + ε)
    """
    return _grpo_with_method(
        log_ratios, rewards,
        clip_eps=clip_eps, kl_coeff=kl_coeff,
        advantage_method="median", advantages=advantages, eps=eps,
        variant_name="gmpo",
    )


def cispo_loss(
    log_ratios: np.ndarray,
    rewards: np.ndarray,
    *,
    beta: float = 1.0,
    margin: float = 0.0,
    advantage_method: str = "vanilla",
    advantages: Optional[np.ndarray] = None,
    eps: float = 1e-8,
) -> LossResult:
    """Contrastive In-Sample Policy Optimization (CISPO).

    Splits each group into winners (above-median reward) and losers
    (below-median), then applies a contrastive InfoNCE-style loss:

    L = -log[ exp(β·s_win) / (exp(β·s_win) + Σ exp(β·s_lose)) ]

    where s = log_ratio (log-probability improvement over reference).

    Parameters
    ----------
    log_ratios : (batch, group) array
    rewards : (batch, group) array
    beta : float
        Contrastive temperature.
    margin : float
        Margin added to winner scores for harder contrastive learning.
    """
    log_ratios = np.asarray(log_ratios, dtype=np.float64)
    rewards = np.asarray(rewards, dtype=np.float64)

    batch, group = log_ratios.shape

    # Split into winners and losers by median reward
    median_r = np.median(rewards, axis=-1, keepdims=True)
    is_winner = rewards >= median_r  # (batch, group) boolean

    # Scaled scores
    scores = beta * log_ratios  # (batch, group)

    # For each batch, compute contrastive loss
    batch_losses = []
    for b in range(batch):
        winner_idx = np.where(is_winner[b])[0]
        loser_idx = np.where(~is_winner[b])[0]

        if len(winner_idx) == 0 or len(loser_idx) == 0:
            # Degenerate case: all same reward → zero loss
            batch_losses.append(0.0)
            continue

        # Mean winner score + margin
        winner_scores = scores[b, winner_idx] + margin
        loser_scores = scores[b, loser_idx]

        # InfoNCE: for each winner, contrast against all losers
        losses_per_winner = []
        for w_score in winner_scores:
            # log-sum-exp of loser scores
            all_scores = np.concatenate([[w_score], loser_scores])
            log_denom = np.logaddexp.reduce(all_scores)
            losses_per_winner.append(-(w_score - log_denom))

        batch_losses.append(float(np.mean(losses_per_winner)))

    total_loss = np.array(batch_losses, dtype=np.float64)
    per_sample = np.broadcast_to(total_loss[:, np.newaxis], (batch, group)).copy()

    return LossResult(
        loss=float(np.mean(total_loss)),
        per_sample=per_sample,
        metadata={
            "beta": beta,
            "margin": margin,
            "mean_winners_per_group": float(np.mean(np.sum(is_winner, axis=-1))),
        },
        variant="cispo",
    )


# ---------------------------------------------------------------------------
# Internal helper for standard-GRPO-style losses with configurable advantages
# ---------------------------------------------------------------------------

def _grpo_with_method(
    log_ratios: np.ndarray,
    rewards: np.ndarray,
    *,
    clip_eps: float,
    kl_coeff: float,
    advantage_method: str,
    advantages: Optional[np.ndarray],
    eps: float,
    variant_name: str,
) -> LossResult:
    """Shared implementation for GRPO-style losses with different advantage methods."""
    log_ratios = np.asarray(log_ratios, dtype=np.float64)
    rewards = np.asarray(rewards, dtype=np.float64)

    if advantages is None:
        adv = compute_advantages(rewards, method=advantage_method, eps=eps).advantages
    else:
        adv = np.asarray(advantages, dtype=np.float64)

    per_sample = _ppo_clip_objective(log_ratios, adv, clip_eps, clip_eps)

    if kl_coeff > 0:
        per_sample = per_sample + kl_coeff * _approx_kl(log_ratios)

    clipped_frac = float(
        np.mean(np.abs(np.exp(log_ratios) - 1.0) > clip_eps)
    )

    return LossResult(
        loss=float(np.mean(per_sample)),
        per_sample=per_sample,
        metadata={
            "advantage_method": advantage_method,
            "clipped_fraction": clipped_frac,
            "mean_kl": float(np.mean(_approx_kl(log_ratios))),
            "mean_advantage": float(np.mean(adv)),
        },
        variant=variant_name,
    )


# ---------------------------------------------------------------------------
# Registry for easy enumeration
# ---------------------------------------------------------------------------

LOSS_REGISTRY: Dict[str, Callable[..., LossResult]] = {
    "vanilla_grpo": grpo_loss,
    "clip_higher": clip_higher_loss,
    "token_level": token_level_loss,
    "sequence_level": sequence_level_loss,
    "no_std": no_std_loss,
    "gspo": gspo_loss,
    "gmpo": gmpo_loss,
    "cispo": cispo_loss,
}
