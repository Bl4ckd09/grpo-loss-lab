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

# Maximum absolute log-ratio to prevent overflow in exp()
_LOG_RATIO_CLAMP = 20.0

# Maximum total elements allowed in a single array to prevent memory exhaustion.
# 10M elements ≈ 80 MB at float64 — generous enough for any realistic research
# workload but prevents accidental or malicious multi-GB allocations.
_MAX_ARRAY_ELEMENTS = 10_000_000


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

    def to_dict(self) -> Dict[str, object]:
        """Serialize to a JSON-compatible dictionary.

        Returns
        -------
        dict
            Contains ``loss``, ``per_sample`` (as nested list),
            ``metadata``, and ``variant``.
        """
        # Convert metadata values: numpy scalars → Python floats
        clean_meta: Dict[str, object] = {}
        for k, v in self.metadata.items():
            if isinstance(v, (np.floating, np.integer)):
                clean_meta[k] = float(v)
            else:
                clean_meta[k] = v
        return {
            "loss": self.loss,
            "per_sample": self.per_sample.tolist(),
            "metadata": clean_meta,
            "variant": self.variant,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, object]) -> "LossResult":
        """Deserialize from a dictionary (inverse of :meth:`to_dict`).

        Parameters
        ----------
        data : dict
            Dictionary with keys ``loss``, ``per_sample``, ``metadata``,
            and ``variant``.

        Returns
        -------
        LossResult

        Raises
        ------
        KeyError
            If required keys are missing.
        TypeError
            If ``per_sample`` cannot be converted to a numpy array.
        """
        per_sample = np.asarray(data["per_sample"], dtype=np.float64)
        return cls(
            loss=float(data["loss"]),
            per_sample=per_sample,
            metadata=dict(data.get("metadata", {})),
            variant=str(data.get("variant", "")),
        )


# ---------------------------------------------------------------------------
# Input validation helpers
# ---------------------------------------------------------------------------


def _validate_array(
    arr: object,
    name: str,
    *,
    max_elements: int = _MAX_ARRAY_ELEMENTS,
) -> np.ndarray:
    """Validate and coerce an input array for safe computation.

    Security checks
    ---------------
    1. Rejects object-dtype arrays that could carry non-numeric payloads.
    2. Caps total element count to prevent memory-exhaustion attacks.
    3. Ensures all values are finite (no NaN / Inf propagation).

    Parameters
    ----------
    arr : array-like
        Input to validate.
    name : str
        Human-readable name used in error messages (e.g. ``"log_ratios"``).
    max_elements : int
        Upper bound on ``arr.size``.

    Returns
    -------
    np.ndarray
        The validated array cast to ``float64``.

    Raises
    ------
    TypeError
        If *arr* is an object-dtype array or cannot be cast to float64.
    ValueError
        If the array exceeds *max_elements* or contains non-finite values.
    """
    # Reject object arrays early — they can smuggle arbitrary Python objects
    # and would bypass numeric-only assumptions in downstream code.
    if isinstance(arr, np.ndarray) and arr.dtype == object:
        raise TypeError(
            f"{name}: object-dtype arrays are not supported. "
            f"Input must be a numeric array."
        )

    try:
        result = np.asarray(arr, dtype=np.float64)
    except (ValueError, TypeError) as exc:
        raise TypeError(
            f"{name}: could not convert input to float64 array. "
            f"Ensure the input is numeric. Original error: {exc}"
        ) from exc

    if result.size > max_elements:
        raise ValueError(
            f"{name}: array has {result.size:,} elements, "
            f"exceeding the safety limit of {max_elements:,}. "
            f"This limit prevents memory exhaustion from unbounded inputs."
        )

    if not np.all(np.isfinite(result)):
        n_nan = int(np.sum(np.isnan(result)))
        n_inf = int(np.sum(np.isinf(result)))
        raise ValueError(
            f"{name}: array contains non-finite values "
            f"({n_nan} NaN, {n_inf} Inf). "
            f"All inputs must be finite."
        )

    return result


def _validate_2d_inputs(
    log_ratios: np.ndarray,
    rewards: np.ndarray,
    variant_name: str,
) -> None:
    """Validate shapes for 2D loss functions.

    Raises
    ------
    ValueError
        If inputs have wrong dimensionality or mismatched shapes.
    """
    if log_ratios.ndim != 2:
        raise ValueError(
            f"{variant_name} expects 2D log_ratios (batch, group), "
            f"got shape {log_ratios.shape}"
        )
    if rewards.ndim != 2:
        raise ValueError(
            f"{variant_name} expects 2D rewards (batch, group), "
            f"got shape {rewards.shape}"
        )
    if log_ratios.shape != rewards.shape:
        raise ValueError(
            f"{variant_name}: log_ratios shape {log_ratios.shape} "
            f"!= rewards shape {rewards.shape}"
        )
    if log_ratios.shape[1] < 2:
        raise ValueError(
            f"{variant_name}: group size must be >= 2, "
            f"got {log_ratios.shape[1]}. GRPO requires multiple responses per prompt."
        )


def _validate_3d_inputs(
    log_ratios: np.ndarray,
    rewards: np.ndarray,
    mask: Optional[np.ndarray],
    variant_name: str,
) -> None:
    """Validate shapes for 3D (token-level) loss functions.

    Raises
    ------
    ValueError
        If inputs have wrong dimensionality or mismatched shapes.
    """
    if log_ratios.ndim != 3:
        raise ValueError(
            f"{variant_name} expects 3D log_ratios (batch, group, seq_len), "
            f"got shape {log_ratios.shape}"
        )
    if rewards.ndim != 2:
        raise ValueError(
            f"{variant_name} expects 2D rewards (batch, group), "
            f"got shape {rewards.shape}"
        )
    if log_ratios.shape[:2] != rewards.shape:
        raise ValueError(
            f"{variant_name}: log_ratios batch/group {log_ratios.shape[:2]} "
            f"!= rewards shape {rewards.shape}"
        )
    if mask is not None and mask.shape != log_ratios.shape:
        raise ValueError(
            f"{variant_name}: mask shape {mask.shape} "
            f"!= log_ratios shape {log_ratios.shape}"
        )


def _safe_exp(log_ratios: np.ndarray) -> np.ndarray:
    """Exponentiate log-ratios with clamping to prevent overflow."""
    clamped = np.clip(log_ratios, -_LOG_RATIO_CLAMP, _LOG_RATIO_CLAMP)
    return np.exp(clamped)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _clip_ratio(log_ratios: np.ndarray, clip_eps: float) -> np.ndarray:
    """Clip the importance ratio in log-space equivalent.

    Returns the *clipped surrogate term* (clipped_ratio * advantage is not
    applied here; only the ratio itself is clipped).
    """
    ratios = _safe_exp(log_ratios)
    return np.clip(ratios, 1.0 - clip_eps, 1.0 + clip_eps)


def _ppo_clip_objective(
    log_ratios: np.ndarray,
    advantages: np.ndarray,
    clip_lo: float,
    clip_hi: float,
) -> np.ndarray:
    """Compute the clipped surrogate objective (per-element).

    Returns the *negative* surrogate (minimization target).

    Raises
    ------
    ValueError
        If ``advantages`` and ``log_ratios`` have different shapes.
        A shape mismatch would cause NumPy to silently broadcast
        (e.g. (N,) with (N, T)), producing incorrect per-token losses.
    """
    if advantages.shape != log_ratios.shape:
        raise ValueError(
            f"_ppo_clip_objective: advantages shape {advantages.shape} "
            f"does not match log_ratios shape {log_ratios.shape}. "
            f"Shapes must be identical to avoid silent broadcasting errors."
        )
    ratios = _safe_exp(log_ratios)
    clipped = np.clip(ratios, 1.0 - clip_lo, 1.0 + clip_hi)
    surr1 = ratios * advantages
    surr2 = clipped * advantages
    # Take the pessimistic (min) estimate, then negate for minimization
    return -np.minimum(surr1, surr2)


def _approx_kl(log_ratios: np.ndarray) -> np.ndarray:
    """Approximate KL divergence: KL ≈ (ratio - 1) - log_ratio."""
    ratios = _safe_exp(log_ratios)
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

    Returns
    -------
    LossResult
        Contains scalar loss, per-sample losses ``(batch, group)``, and
        metadata with keys ``clipped_fraction``, ``mean_kl``,
        ``mean_advantage``.

    Raises
    ------
    ValueError
        If inputs have wrong shape or group size < 2.
    """
    log_ratios = _validate_array(log_ratios, "grpo_loss:log_ratios")
    rewards = _validate_array(rewards, "grpo_loss:rewards")
    _validate_2d_inputs(log_ratios, rewards, "grpo_loss")

    if advantages is None:
        adv = compute_advantages(rewards, method=advantage_method, eps=eps).advantages
    else:
        adv = _validate_array(advantages, "grpo_loss:advantages")

    per_sample = _ppo_clip_objective(log_ratios, adv, clip_eps, clip_eps)

    if kl_coeff > 0:
        kl = _approx_kl(log_ratios)
        per_sample = per_sample + kl_coeff * kl

    clipped_frac = float(
        np.mean(np.abs(_safe_exp(log_ratios) - 1.0) > clip_eps)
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

    Parameters
    ----------
    log_ratios : (batch, group) array
    rewards : (batch, group) array
    clip_eps_lo : float
        Lower clipping bound (symmetric for negative advantages).
    clip_eps_hi : float
        Upper clipping bound (wider for positive advantages).
    kl_coeff : float
        KL penalty coefficient.
    advantage_method : str
        Advantage normalization method.
    advantages : array, optional
        Pre-computed advantages.
    eps : float
        Numerical stability constant.

    Returns
    -------
    LossResult

    Raises
    ------
    ValueError
        If inputs have wrong shape.
    """
    log_ratios = _validate_array(log_ratios, "clip_higher_loss:log_ratios")
    rewards = _validate_array(rewards, "clip_higher_loss:rewards")
    _validate_2d_inputs(log_ratios, rewards, "clip_higher_loss")

    if advantages is None:
        adv = compute_advantages(rewards, method=advantage_method, eps=eps).advantages
    else:
        adv = _validate_array(advantages, "clip_higher_loss:advantages")

    ratios = _safe_exp(log_ratios)

    # Asymmetric clipping: wider upper bound for positive advantages.
    # The lower bound is always symmetric (1 - clip_eps_lo) regardless of
    # advantage sign; only the upper bound widens for positive advantages.
    hi_bound = np.where(adv > 0, 1.0 + clip_eps_hi, 1.0 + clip_eps_lo)
    lo_bound = 1.0 - clip_eps_lo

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
    clip_eps : float
        Clipping epsilon.
    kl_coeff : float
        KL penalty coefficient.
    advantage_method : str
        Advantage normalization method.
    advantages : array, optional
        Pre-computed advantages.
    eps : float
        Numerical stability constant.

    Returns
    -------
    LossResult
        ``per_sample`` has shape ``(batch, group)`` — mean loss over valid
        tokens per response.

    Raises
    ------
    ValueError
        If ``log_ratios`` is not 3D, or mask shape mismatches.
    """
    log_ratios = _validate_array(log_ratios, "token_level_loss:log_ratios")
    rewards = _validate_array(rewards, "token_level_loss:rewards")

    if mask is not None:
        mask = _validate_array(mask, "token_level_loss:mask")

    _validate_3d_inputs(log_ratios, rewards, mask, "token_level_loss")

    batch, group, seq_len = log_ratios.shape

    if mask is None:
        mask = np.ones_like(log_ratios)

    if advantages is None:
        adv = compute_advantages(rewards, method=advantage_method, eps=eps).advantages
    else:
        adv = _validate_array(advantages, "token_level_loss:advantages")

    # Expand advantages to token level: (batch, group, 1)
    adv_expanded = adv[..., np.newaxis]

    # Per-token clipped surrogate
    ratios = _safe_exp(log_ratios)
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
    clip_eps : float
        Clipping epsilon.
    kl_coeff : float
        KL penalty coefficient.
    advantage_method : str
        Advantage normalization method.
    advantages : array, optional
        Pre-computed advantages.
    eps : float
        Numerical stability constant.

    Returns
    -------
    LossResult

    Raises
    ------
    ValueError
        If ``log_ratios`` is not 2D or 3D, or shapes are mismatched.
    """
    log_ratios = _validate_array(log_ratios, "sequence_level_loss:log_ratios")
    rewards = _validate_array(rewards, "sequence_level_loss:rewards")

    if log_ratios.ndim == 3:
        if mask is not None:
            mask = _validate_array(mask, "sequence_level_loss:mask")
        _validate_3d_inputs(log_ratios, rewards, mask, "sequence_level_loss")
        if mask is None:
            mask = np.ones_like(log_ratios)
        # Sum log-ratios over tokens to get sequence-level log-ratio
        seq_log_ratios = np.sum(log_ratios * mask, axis=-1)
    elif log_ratios.ndim == 2:
        _validate_2d_inputs(log_ratios, rewards, "sequence_level_loss")
        seq_log_ratios = log_ratios
    else:
        raise ValueError(
            f"sequence_level_loss expects 2D or 3D log_ratios, "
            f"got shape {log_ratios.shape}"
        )

    if advantages is None:
        adv = compute_advantages(rewards, method=advantage_method, eps=eps).advantages
    else:
        adv = _validate_array(advantages, "sequence_level_loss:advantages")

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
        Log importance ratios.
    rewards : (batch, group) array
        Per-response rewards.
    beta : float
        Temperature for the sigmoid. Higher β → sharper preference.
    advantage_method : str
        Not used directly by GSPO (included for API consistency).
    advantages : array, optional
        Not used directly by GSPO (included for API consistency).
    eps : float
        Numerical stability constant.

    Returns
    -------
    LossResult
        ``per_sample`` is broadcast to ``(batch, group)`` for shape
        consistency (GSPO produces per-batch losses, not per-response).

    Raises
    ------
    ValueError
        If inputs have wrong shape.
    """
    log_ratios = _validate_array(log_ratios, "gspo_loss:log_ratios")
    rewards = _validate_array(rewards, "gspo_loss:rewards")
    _validate_2d_inputs(log_ratios, rewards, "gspo_loss")

    batch, group = log_ratios.shape
    pair_count = group * (group - 1)

    # Vectorized pairwise comparisons using broadcasting
    # lr_i shape: (batch, group, 1), lr_j shape: (batch, 1, group)
    lr_i = log_ratios[:, :, np.newaxis]  # (batch, group, 1)
    lr_j = log_ratios[:, np.newaxis, :]  # (batch, 1, group)
    r_i = rewards[:, :, np.newaxis]       # (batch, group, 1)
    r_j = rewards[:, np.newaxis, :]       # (batch, 1, group)

    # Preference mask: (batch, group, group) — i preferred over j
    preferred = (r_i > r_j).astype(np.float64)

    # Pairwise log-ratio differences scaled by beta
    diff = beta * (lr_i - lr_j)  # (batch, group, group)

    # Numerically stable log-sigmoid: log σ(x) = -log(1 + exp(-x))
    # Clamp diff to prevent overflow in logaddexp
    diff_clamped = np.clip(diff, -_LOG_RATIO_CLAMP * beta, _LOG_RATIO_CLAMP * beta)
    log_sig = -np.logaddexp(0.0, -diff_clamped)  # (batch, group, group)

    # Mask out self-pairs (diagonal)
    diag_mask = 1.0 - np.eye(group)[np.newaxis, :, :]  # (1, group, group)

    # Sum over all ordered pairs, weighted by preference
    pairwise_loss = -preferred * log_sig * diag_mask  # (batch, group, group)
    total_loss = np.sum(pairwise_loss, axis=(1, 2))  # (batch,)

    # Normalize by number of ordered pairs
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


def dapo_loss(
    log_ratios: np.ndarray,
    rewards: np.ndarray,
    *,
    clip_eps_lo: float = 0.2,
    clip_eps_hi: float = 0.28,
    advantage_method: str = "no_std",
    advantages: Optional[np.ndarray] = None,
    eps: float = 1e-8,
) -> LossResult:
    """Dynamic Adaptive Policy Optimization (DAPO).

    DAPO combines several modifications to vanilla GRPO:

    1. **No KL penalty**: Removes the KL regularization entirely.
    2. **Clip-higher**: Uses asymmetric clipping (wider upper bound for
       positive advantages) to encourage exploration.
    3. **No-std advantages**: Uses ``(r - mean)`` without std normalization
       to avoid instability with low-variance reward groups.
    4. **Dynamic sampling**: In practice, DAPO dynamically adjusts the
       group composition; here we implement the loss formulation.

    L = -E[min(ρ·A, clip(ρ, 1-ε_lo, 1+ε_hi)·A)]
    where A = r - mean(r) (no std normalization).

    Parameters
    ----------
    log_ratios : (batch, group) array
        Log importance ratios.
    rewards : (batch, group) array
        Per-response rewards.
    clip_eps_lo : float
        Lower clipping bound.
    clip_eps_hi : float
        Upper clipping bound (wider for positive advantages).
    advantage_method : str
        Advantage normalization method.  Defaults to ``"no_std"`` per
        the DAPO formulation.
    advantages : array, optional
        Pre-computed advantages.
    eps : float
        Numerical stability constant.

    Returns
    -------
    LossResult

    Raises
    ------
    ValueError
        If inputs have wrong shape.
    """
    log_ratios = _validate_array(log_ratios, "dapo_loss:log_ratios")
    rewards = _validate_array(rewards, "dapo_loss:rewards")
    _validate_2d_inputs(log_ratios, rewards, "dapo_loss")

    if advantages is None:
        adv = compute_advantages(rewards, method=advantage_method, eps=eps).advantages
    else:
        adv = _validate_array(advantages, "dapo_loss:advantages")

    ratios = _safe_exp(log_ratios)

    # Asymmetric clipping: wider upper bound for positive advantages
    hi_bound = np.where(adv > 0, 1.0 + clip_eps_hi, 1.0 + clip_eps_lo)
    lo_bound = 1.0 - clip_eps_lo

    clipped = np.clip(ratios, lo_bound, hi_bound)
    surr1 = ratios * adv
    surr2 = clipped * adv
    per_sample = -np.minimum(surr1, surr2)

    # DAPO: no KL penalty by design

    clipped_frac = float(
        np.mean(
            (ratios < lo_bound) | (ratios > np.where(adv > 0, 1.0 + clip_eps_hi, 1.0 + clip_eps_lo))
        )
    )

    return LossResult(
        loss=float(np.mean(per_sample)),
        per_sample=per_sample,
        metadata={
            "clip_eps_lo": clip_eps_lo,
            "clip_eps_hi": clip_eps_hi,
            "clipped_fraction": clipped_frac,
            "advantage_method": advantage_method,
            "mean_advantage": float(np.mean(adv)),
        },
        variant="dapo",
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
        Log importance ratios.
    rewards : (batch, group) array
        Per-response rewards.
    beta : float
        Contrastive temperature.
    margin : float
        Margin added to winner scores.  Larger margin boosts winner
        scores, making the contrastive objective easier to satisfy.
    advantage_method : str
        Not used directly by CISPO (included for API consistency).
    advantages : array, optional
        Not used directly by CISPO (included for API consistency).
    eps : float
        Numerical stability constant.

    Returns
    -------
    LossResult
        ``per_sample`` is broadcast to ``(batch, group)`` for shape
        consistency (CISPO produces per-batch losses, not per-response).

    Raises
    ------
    ValueError
        If inputs have wrong shape.
    """
    log_ratios = _validate_array(log_ratios, "cispo_loss:log_ratios")
    rewards = _validate_array(rewards, "cispo_loss:rewards")
    _validate_2d_inputs(log_ratios, rewards, "cispo_loss")

    batch, group = log_ratios.shape

    # Split into winners and losers by median reward
    median_r = np.median(rewards, axis=-1, keepdims=True)
    is_winner = rewards >= median_r  # (batch, group) boolean
    is_loser = ~is_winner

    # Scaled scores with clamping for numerical stability
    scores = np.clip(beta * log_ratios, -_LOG_RATIO_CLAMP * beta, _LOG_RATIO_CLAMP * beta)

    # Fully vectorized InfoNCE computation using masked operations.
    # For each batch element, we compute:
    #   L = -mean_over_winners[ s_win + margin - logsumexp(s_win + margin, s_lose_1, ...) ]
    #
    # We use -inf masking: scores of non-participating entries are set to
    # -inf so they contribute zero to logsumexp.

    n_winners = np.sum(is_winner, axis=-1)  # (batch,)
    n_losers = np.sum(is_loser, axis=-1)    # (batch,)
    has_both = (n_winners > 0) & (n_losers > 0)  # (batch,)

    # Winner scores with margin added; non-winners get -inf
    winner_scores = np.where(is_winner, scores + margin, -np.inf)  # (batch, group)
    # Loser scores; non-losers get -inf
    loser_scores = np.where(is_loser, scores, -np.inf)  # (batch, group)

    # For each winner i, compute logsumexp over [s_win_i + margin, all loser scores].
    # Expand for broadcasting: winner (batch, group, 1) vs losers (batch, 1, group)
    # Pairwise matrix: (batch, group_as_winner, group_as_loser)
    loser_expanded = loser_scores[:, np.newaxis, :]  # (batch, 1, group)

    # For each winner position, the logsumexp denominator is:
    #   logsumexp(winner_score_i, loser_score_1, ..., loser_score_k)
    # We compute logsumexp of losers first, then combine with winner score.
    loser_lse = np.logaddexp.reduce(loser_expanded, axis=-1)  # (batch, 1)
    loser_lse = np.broadcast_to(loser_lse, (batch, group))    # (batch, group)

    # Full denominator: logsumexp(winner_i, loser_lse)
    log_denom = np.logaddexp(winner_scores, loser_lse)  # (batch, group)

    # Per-element InfoNCE loss: -(s_win + margin - log_denom), only for winners
    per_element_loss = -(winner_scores - log_denom)  # (batch, group)

    # Mask out non-winners and average over winners per batch
    per_element_loss = np.where(is_winner, per_element_loss, 0.0)
    # Safe division: avoid divide-by-zero for degenerate groups
    safe_n_winners = np.maximum(n_winners, 1).astype(np.float64)
    batch_losses = np.sum(per_element_loss, axis=-1) / safe_n_winners  # (batch,)
    # Zero out degenerate batches (all winners or all losers)
    batch_losses = np.where(has_both, batch_losses, 0.0)

    per_sample = np.broadcast_to(batch_losses[:, np.newaxis], (batch, group)).copy()

    return LossResult(
        loss=float(np.mean(batch_losses)),
        per_sample=per_sample,
        metadata={
            "beta": beta,
            "margin": margin,
            "mean_winners_per_group": float(np.mean(np.sum(is_winner, axis=-1))),
        },
        variant="cispo",
    )


def dr_grpo_loss(
    log_ratios: np.ndarray,
    rewards: np.ndarray,
    *,
    clip_eps: float = 0.2,
    kl_coeff: float = 0.1,
    kl_target: float = 0.01,
    kl_horizon: float = 2.0,
    advantage_method: str = "vanilla",
    advantages: Optional[np.ndarray] = None,
    eps: float = 1e-8,
) -> LossResult:
    """Dynamic Regularized GRPO (Dr. GRPO).

    Like vanilla GRPO, but the KL penalty coefficient is *adaptive*: it
    increases when the actual KL divergence exceeds a target and decreases
    when the KL is below target. This creates a soft trust-region that
    automatically balances exploration and exploitation.

    The effective KL coefficient is:

        β_eff = β · max(1, KL_actual / KL_target)

    When KL_actual ≤ KL_target, β_eff = β (the base coefficient).
    When KL_actual > KL_target, the penalty grows proportionally,
    capped at ``kl_horizon × β`` to prevent runaway penalties.

    Parameters
    ----------
    log_ratios : (batch, group) array
        Log importance ratios.
    rewards : (batch, group) array
        Per-response rewards.
    clip_eps : float
        Symmetric clipping epsilon.
    kl_coeff : float
        Base KL penalty coefficient β.
    kl_target : float
        Target KL divergence.  When the actual KL exceeds this, the
        effective coefficient scales up.
    kl_horizon : float
        Maximum multiplier for the KL coefficient (caps at
        ``kl_horizon × kl_coeff``).
    advantage_method : str
        Advantage normalization method.
    advantages : array, optional
        Pre-computed advantages.
    eps : float
        Numerical stability constant.

    Returns
    -------
    LossResult
        Contains metadata with ``kl_coeff_effective`` showing the
        dynamically adjusted coefficient.

    Raises
    ------
    ValueError
        If inputs have wrong shape or kl_target <= 0.
    """
    if kl_target <= 0:
        raise ValueError(
            f"dr_grpo_loss: kl_target must be > 0, got {kl_target}"
        )
    if kl_horizon < 1.0:
        raise ValueError(
            f"dr_grpo_loss: kl_horizon must be >= 1.0, got {kl_horizon}"
        )

    log_ratios = _validate_array(log_ratios, "dr_grpo_loss:log_ratios")
    rewards = _validate_array(rewards, "dr_grpo_loss:rewards")
    _validate_2d_inputs(log_ratios, rewards, "dr_grpo_loss")

    if advantages is None:
        adv = compute_advantages(rewards, method=advantage_method, eps=eps).advantages
    else:
        adv = _validate_array(advantages, "dr_grpo_loss:advantages")

    # Compute actual KL divergence
    kl = _approx_kl(log_ratios)
    mean_kl = float(np.mean(kl))

    # Adaptive coefficient: scale up when KL exceeds target
    kl_multiplier = max(1.0, mean_kl / (kl_target + eps))
    kl_multiplier = min(kl_multiplier, kl_horizon)
    kl_coeff_eff = kl_coeff * kl_multiplier

    # Clipped surrogate
    per_sample = _ppo_clip_objective(log_ratios, adv, clip_eps, clip_eps)

    # Apply adaptive KL penalty
    if kl_coeff_eff > 0:
        per_sample = per_sample + kl_coeff_eff * kl

    clipped_frac = float(
        np.mean(np.abs(_safe_exp(log_ratios) - 1.0) > clip_eps)
    )

    return LossResult(
        loss=float(np.mean(per_sample)),
        per_sample=per_sample,
        metadata={
            "clipped_fraction": clipped_frac,
            "mean_kl": mean_kl,
            "kl_coeff_effective": kl_coeff_eff,
            "kl_multiplier": kl_multiplier,
            "kl_target": kl_target,
            "mean_advantage": float(np.mean(adv)),
        },
        variant="dr_grpo",
    )


def rebel_loss(
    log_ratios: np.ndarray,
    rewards: np.ndarray,
    *,
    beta: float = 1.0,
    advantage_method: str = "vanilla",
    advantages: Optional[np.ndarray] = None,
    eps: float = 1e-8,
) -> LossResult:
    """Regret-based loss (REBEL-style).

    REBEL (Regret-Bounded Exploration for Language models) reformulates
    the policy optimization as regret minimization. Instead of using
    clipped surrogate objectives, REBEL minimizes the squared difference
    between the log-ratio and the scaled advantage:

    L = E[ (log_ratio - A / β)² ]

    This formulation naturally regularizes: the policy is pulled toward
    log-ratios that are proportional to the advantage, with β controlling
    the trade-off. Larger β → smaller target log-ratios → more conservative.

    Parameters
    ----------
    log_ratios : (batch, group) array
        Log importance ratios.
    rewards : (batch, group) array
        Per-response rewards.
    beta : float
        Temperature controlling the target policy shift magnitude.
        Higher β → more conservative updates.
    advantage_method : str
        Advantage normalization method.
    advantages : array, optional
        Pre-computed advantages.
    eps : float
        Numerical stability constant.

    Returns
    -------
    LossResult

    Raises
    ------
    ValueError
        If inputs have wrong shape or beta <= 0.
    """
    if beta <= 0:
        raise ValueError(
            f"rebel_loss: beta must be > 0, got {beta}"
        )

    log_ratios = _validate_array(log_ratios, "rebel_loss:log_ratios")
    rewards = _validate_array(rewards, "rebel_loss:rewards")
    _validate_2d_inputs(log_ratios, rewards, "rebel_loss")

    if advantages is None:
        adv = compute_advantages(rewards, method=advantage_method, eps=eps).advantages
    else:
        adv = _validate_array(advantages, "rebel_loss:advantages")

    # Target log-ratio: advantage scaled by inverse temperature
    target = adv / beta

    # Squared error loss: penalizes deviation from the target
    per_sample = (log_ratios - target) ** 2

    return LossResult(
        loss=float(np.mean(per_sample)),
        per_sample=per_sample,
        metadata={
            "beta": beta,
            "mean_target": float(np.mean(target)),
            "mean_kl": float(np.mean(_approx_kl(log_ratios))),
            "mean_advantage": float(np.mean(adv)),
        },
        variant="rebel",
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
    log_ratios = _validate_array(log_ratios, f"{variant_name}:log_ratios")
    rewards = _validate_array(rewards, f"{variant_name}:rewards")
    _validate_2d_inputs(log_ratios, rewards, variant_name)

    if advantages is None:
        adv = compute_advantages(rewards, method=advantage_method, eps=eps).advantages
    else:
        adv = _validate_array(advantages, f"{variant_name}:advantages")

    per_sample = _ppo_clip_objective(log_ratios, adv, clip_eps, clip_eps)

    if kl_coeff > 0:
        per_sample = per_sample + kl_coeff * _approx_kl(log_ratios)

    clipped_frac = float(
        np.mean(np.abs(_safe_exp(log_ratios) - 1.0) > clip_eps)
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
    "dapo": dapo_loss,
    "dr_grpo": dr_grpo_loss,
    "rebel": rebel_loss,
}

# Short descriptions for each variant, used by list_variants().
_VARIANT_DESCRIPTIONS: Dict[str, str] = {
    "vanilla_grpo": "Standard GRPO with symmetric PPO clipping (DeepSeek-R1 style)",
    "clip_higher": "Asymmetric clipping — wider upper bound for positive advantages",
    "token_level": "Per-token importance ratios with sequence-level advantages (3D input)",
    "sequence_level": "Aggregated log-ratios over the full sequence (2D or 3D input)",
    "no_std": "Mean-subtracted advantages without std normalization",
    "gspo": "Group-Sampled Preference Optimization — pairwise log-sigmoid loss",
    "gmpo": "Group Median Policy Optimization — median baseline with MAD scaling",
    "cispo": "Contrastive In-Sample Policy Optimization — InfoNCE-style contrastive loss",
    "dapo": "Dynamic Adaptive Policy Optimization — clip-higher + no-std, no KL penalty",
    "dr_grpo": "Dynamic Regularized GRPO — adaptive KL coefficient scaling",
    "rebel": "Regret-based loss — squared difference (log_ratio - A/beta)^2",
}


def list_variants() -> Dict[str, str]:
    """Return a mapping of variant names to human-readable descriptions.

    This is a convenience function for discoverability — it tells new
    users which loss variants are available and what each one does.

    Returns
    -------
    dict
        ``{variant_name: description}`` for every registered variant.

    Examples
    --------
    >>> for name, desc in list_variants().items():
    ...     print(f"{name}: {desc}")
    """
    return {
        name: _VARIANT_DESCRIPTIONS.get(name, "(no description)")
        for name in LOSS_REGISTRY
    }
