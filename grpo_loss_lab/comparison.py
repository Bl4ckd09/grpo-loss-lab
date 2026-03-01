"""Side-by-side comparison of GRPO loss variants.

Provides utilities to run multiple loss variants on the same inputs and
aggregate the results for easy analysis and visualization.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from grpo_loss_lab.losses import LOSS_REGISTRY, LossResult, _validate_array


@dataclass
class ComparisonResult:
    """Results from comparing multiple loss variants on identical inputs."""

    results: Dict[str, LossResult]
    """Mapping from variant name to its LossResult."""

    inputs: Dict[str, np.ndarray]
    """Copy of the shared inputs used for comparison."""

    def losses(self) -> Dict[str, float]:
        """Return scalar loss for each variant."""
        return {name: r.loss for name, r in self.results.items()}

    def ranked(self, ascending: bool = True) -> List[tuple[str, float]]:
        """Return variants sorted by loss value.

        Parameters
        ----------
        ascending : bool
            If True (default), lowest loss first.
        """
        items = list(self.losses().items())
        items.sort(key=lambda x: x[1], reverse=not ascending)
        return items

    def summary(self) -> str:
        """Human-readable summary table."""
        lines = [
            f"{'Variant':<20s} {'Loss':>12s} {'Mean Adv':>12s} {'Mean KL':>12s}",
            "-" * 58,
        ]
        for name, result in sorted(self.results.items(), key=lambda x: x[1].loss):
            adv = result.metadata.get("mean_advantage", float("nan"))
            kl = result.metadata.get("mean_kl", float("nan"))
            lines.append(f"{name:<20s} {result.loss:>12.6f} {adv:>12.6f} {kl:>12.6f}")
        return "\n".join(lines)


def compare_variants(
    log_ratios: np.ndarray,
    rewards: np.ndarray,
    *,
    variants: Optional[Sequence[str]] = None,
    mask: Optional[np.ndarray] = None,
    clip_eps: float = 0.2,
    kl_coeff: float = 0.0,
    beta: float = 1.0,
    advantage_method: str = "vanilla",
    extra_kwargs: Optional[Dict[str, Dict[str, Any]]] = None,
) -> ComparisonResult:
    """Run multiple GRPO loss variants on the same inputs.

    Parameters
    ----------
    log_ratios : (batch, group) or (batch, group, seq_len) array
        Log importance ratios.  For token-level and sequence-level
        variants, 3D input is required.
    rewards : (batch, group) array
        Per-response rewards.
    variants : sequence of str, optional
        Which variants to compare.  Defaults to all registered variants
        that are compatible with the input shape.
    mask : (batch, group, seq_len) array, optional
        Token-level mask for 3D inputs (1=valid, 0=pad).  Used for
        token/sequence-level variants and for masked aggregation when
        converting 3D log_ratios to 2D for other variants.
    clip_eps : float
        Default clipping epsilon.
    kl_coeff : float
        Default KL penalty coefficient.
    beta : float
        Temperature for GSPO / CISPO.
    advantage_method : str
        Default advantage normalization.
    extra_kwargs : dict, optional
        Per-variant keyword overrides, e.g.
        ``{"clip_higher": {"clip_eps_hi": 0.3}}``.

    Returns
    -------
    ComparisonResult
    """
    log_ratios = _validate_array(log_ratios, "compare_variants:log_ratios")
    rewards = _validate_array(rewards, "compare_variants:rewards")
    extra_kwargs = extra_kwargs or {}

    is_3d = log_ratios.ndim == 3
    user_requested_variants = variants is not None

    if variants is None:
        if is_3d:
            variants = list(LOSS_REGISTRY.keys())
        else:
            # Exclude token/sequence level when we only have 2D ratios
            variants = [
                v for v in LOSS_REGISTRY
                if v not in ("token_level", "sequence_level")
            ]

    # For 2D-only variants with 3D input, aggregate log_ratios to 2D.
    # When a mask is provided, apply it before summing so that padding
    # tokens do not inflate the sequence-level log-ratio.
    if is_3d:
        if mask is not None:
            mask_arr = _validate_array(mask, "compare_variants:mask")
            if mask_arr.shape != log_ratios.shape:
                raise ValueError(
                    f"mask shape {mask_arr.shape} does not match "
                    f"log_ratios shape {log_ratios.shape}; "
                    f"expected (batch, group, seq_len)."
                )
            log_ratios_2d = np.sum(log_ratios * mask_arr, axis=-1)
        else:
            log_ratios_2d = np.sum(log_ratios, axis=-1)
    else:
        log_ratios_2d = log_ratios

    results: Dict[str, LossResult] = {}
    skipped: list[str] = []

    for name in variants:
        if name not in LOSS_REGISTRY:
            raise ValueError(
                f"Unknown variant '{name}'. "
                f"Available: {list(LOSS_REGISTRY.keys())}"
            )

        fn = LOSS_REGISTRY[name]
        kwargs: Dict[str, Any] = {}
        # Use 3D log_ratios only for token/sequence-level variants
        use_3d = name in ("token_level", "sequence_level") and is_3d
        lr = log_ratios if use_3d else log_ratios_2d

        # Build kwargs based on variant
        if name == "vanilla_grpo":
            kwargs.update(
                clip_eps=clip_eps,
                kl_coeff=kl_coeff,
                advantage_method=advantage_method,
            )
        elif name in ("no_std", "gmpo"):
            # These override advantage_method internally
            kwargs.update(
                clip_eps=clip_eps,
                kl_coeff=kl_coeff,
            )
        elif name == "clip_higher":
            kwargs.update(
                clip_eps_lo=clip_eps,
                clip_eps_hi=clip_eps * 1.4,  # default asymmetry
                kl_coeff=kl_coeff,
                advantage_method=advantage_method,
            )
        elif name in ("token_level", "sequence_level"):
            if not is_3d:
                skipped.append(name)
                continue
            kwargs.update(
                clip_eps=clip_eps,
                kl_coeff=kl_coeff,
                advantage_method=advantage_method,
            )
            if mask is not None:
                kwargs["mask"] = mask_arr
        elif name == "gspo":
            kwargs.update(beta=beta, advantage_method=advantage_method)
        elif name == "cispo":
            kwargs.update(beta=beta, advantage_method=advantage_method)

        # Apply per-variant overrides
        kwargs.update(extra_kwargs.get(name, {}))

        results[name] = fn(lr, rewards, **kwargs)

    # Warn when user explicitly requested variants that were skipped
    if skipped and user_requested_variants:
        warnings.warn(
            f"Skipped variants incompatible with 2D input: {skipped}. "
            f"Provide 3D log_ratios to include token/sequence-level variants.",
            stacklevel=2,
        )

    return ComparisonResult(
        results=results,
        inputs={"log_ratios": log_ratios.copy(), "rewards": rewards.copy()},
    )


def sweep_parameter(
    log_ratios: np.ndarray,
    rewards: np.ndarray,
    param_name: str,
    param_values: Sequence[float],
    *,
    variants: Optional[Sequence[str]] = None,
    base_kwargs: Optional[Dict[str, Any]] = None,
) -> Dict[str, List[float]]:
    """Sweep a single parameter across values and collect losses.

    Parameters
    ----------
    param_name : str
        Parameter to sweep (e.g. ``"clip_eps"``, ``"kl_coeff"``, ``"beta"``).
    param_values : sequence of float
        Values to try.
    variants : sequence of str, optional
        Which variants to include.
    base_kwargs : dict, optional
        Base keyword arguments for :func:`compare_variants`.

    Returns
    -------
    dict
        Mapping from variant name to list of loss values (one per param value).
    """
    base_kwargs = dict(base_kwargs or {})
    all_losses: Dict[str, List[float]] = {}

    for val in param_values:
        kwargs = {**base_kwargs, param_name: val}
        result = compare_variants(
            log_ratios, rewards, variants=variants, **kwargs,
        )
        for name, lr in result.results.items():
            all_losses.setdefault(name, []).append(lr.loss)

    return all_losses
