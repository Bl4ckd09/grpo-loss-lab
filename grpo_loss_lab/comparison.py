"""Side-by-side comparison of GRPO loss variants.

Provides utilities to run multiple loss variants on the same inputs and
aggregate the results for easy analysis and visualization, including
parameter sensitivity analysis.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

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

    def to_dict(self) -> Dict[str, object]:
        """Serialize to a JSON-compatible dictionary.

        Returns
        -------
        dict
            Contains ``results`` (each as a serialized LossResult dict)
            and ``inputs`` (as nested lists).
        """
        return {
            "results": {
                name: result.to_dict()
                for name, result in self.results.items()
            },
            "inputs": {
                name: arr.tolist()
                for name, arr in self.inputs.items()
            },
        }

    @classmethod
    def from_dict(cls, data: Dict[str, object]) -> "ComparisonResult":
        """Deserialize from a dictionary (inverse of :meth:`to_dict`).

        Parameters
        ----------
        data : dict
            Dictionary with ``results`` and ``inputs`` keys as produced
            by :meth:`to_dict`.

        Returns
        -------
        ComparisonResult

        Raises
        ------
        KeyError
            If required keys are missing.
        """
        results = {
            name: LossResult.from_dict(result_dict)
            for name, result_dict in data["results"].items()
        }
        inputs = {
            name: np.asarray(arr, dtype=np.float64)
            for name, arr in data["inputs"].items()
        }
        return cls(results=results, inputs=inputs)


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
        elif name == "dapo":
            kwargs.update(
                clip_eps_lo=clip_eps,
                clip_eps_hi=clip_eps * 1.4,
            )
        elif name == "dr_grpo":
            kwargs.update(
                clip_eps=clip_eps,
                kl_coeff=max(kl_coeff, 0.1),  # dr_grpo needs nonzero kl_coeff
                advantage_method=advantage_method,
            )
        elif name == "rebel":
            kwargs.update(
                beta=beta,
                advantage_method=advantage_method,
            )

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


@dataclass
class GridSweepResult:
    """Results from a 2D parameter grid sweep.

    Attributes
    ----------
    param1_name : str
        Name of the first swept parameter (rows).
    param2_name : str
        Name of the second swept parameter (columns).
    param1_values : list of float
        Values swept for the first parameter.
    param2_values : list of float
        Values swept for the second parameter.
    grids : dict
        ``{variant_name: 2D np.ndarray}`` where ``grid[i, j]`` is the
        loss at ``(param1_values[i], param2_values[j])``.
    """

    param1_name: str
    param2_name: str
    param1_values: List[float]
    param2_values: List[float]
    grids: Dict[str, np.ndarray]

    def to_dict(self) -> Dict[str, object]:
        """Serialize to a JSON-compatible dictionary.

        Returns
        -------
        dict
            Contains ``param1_name``, ``param2_name``, ``param1_values``,
            ``param2_values``, and ``grids`` (values as nested lists).
        """
        return {
            "param1_name": self.param1_name,
            "param2_name": self.param2_name,
            "param1_values": list(self.param1_values),
            "param2_values": list(self.param2_values),
            "grids": {name: grid.tolist() for name, grid in self.grids.items()},
        }

    @classmethod
    def from_dict(cls, data: Dict[str, object]) -> "GridSweepResult":
        """Deserialize from a dictionary (inverse of :meth:`to_dict`).

        Parameters
        ----------
        data : dict
            Dictionary as produced by :meth:`to_dict`.

        Returns
        -------
        GridSweepResult

        Raises
        ------
        KeyError
            If required keys are missing.
        """
        grids = {
            name: np.asarray(grid, dtype=np.float64)
            for name, grid in data["grids"].items()
        }
        return cls(
            param1_name=str(data["param1_name"]),
            param2_name=str(data["param2_name"]),
            param1_values=list(data["param1_values"]),
            param2_values=list(data["param2_values"]),
            grids=grids,
        )


def grid_sweep(
    log_ratios: np.ndarray,
    rewards: np.ndarray,
    param1_name: str,
    param1_values: Sequence[float],
    param2_name: str,
    param2_values: Sequence[float],
    *,
    variants: Optional[Sequence[str]] = None,
    base_kwargs: Optional[Dict[str, Any]] = None,
) -> GridSweepResult:
    """Sweep two parameters simultaneously and collect a loss grid.

    Creates a 2D grid of loss values for each variant by iterating
    over all combinations of ``param1_values`` and ``param2_values``.

    Parameters
    ----------
    log_ratios : (batch, group) or (batch, group, seq_len) array
        Log importance ratios.
    rewards : (batch, group) array
        Per-response rewards.
    param1_name : str
        First parameter to sweep (e.g. ``"clip_eps"``).
    param1_values : sequence of float
        Values for the first parameter (rows).
    param2_name : str
        Second parameter to sweep (e.g. ``"kl_coeff"``).
    param2_values : sequence of float
        Values for the second parameter (columns).
    variants : sequence of str, optional
        Which variants to include.
    base_kwargs : dict, optional
        Base keyword arguments for :func:`compare_variants`.

    Returns
    -------
    GridSweepResult
        Contains 2D loss grids per variant.

    Raises
    ------
    ValueError
        If ``param1_name == param2_name`` (the two parameters must differ).
    """
    if param1_name == param2_name:
        raise ValueError(
            f"param1_name and param2_name must be different, "
            f"got '{param1_name}' for both."
        )

    base_kwargs = dict(base_kwargs or {})
    p1_vals = list(param1_values)
    p2_vals = list(param2_values)

    # Accumulate losses: {variant: [[loss_j for j in p2] for i in p1]}
    all_losses: Dict[str, List[List[float]]] = {}

    for v1 in p1_vals:
        row_losses: Dict[str, List[float]] = {}
        for v2 in p2_vals:
            kwargs = {**base_kwargs, param1_name: v1, param2_name: v2}
            result = compare_variants(
                log_ratios, rewards, variants=variants, **kwargs,
            )
            for name, lr in result.results.items():
                row_losses.setdefault(name, []).append(lr.loss)

        for name, losses in row_losses.items():
            all_losses.setdefault(name, []).append(losses)

    grids = {name: np.array(rows) for name, rows in all_losses.items()}

    return GridSweepResult(
        param1_name=param1_name,
        param2_name=param2_name,
        param1_values=p1_vals,
        param2_values=p2_vals,
        grids=grids,
    )


# ---------------------------------------------------------------------------
# Sensitivity analysis
# ---------------------------------------------------------------------------

@dataclass
class SensitivityResult:
    """Results from parameter sensitivity analysis.

    Attributes
    ----------
    sensitivities : dict
        ``{variant_name: {param_name: float}}`` — the numerical
        derivative (sensitivity) of loss with respect to each parameter.
    base_losses : dict
        ``{variant_name: float}`` — loss at the base parameter values.
    param_names : list of str
        Names of the parameters analyzed.
    delta : float
        Perturbation size used for finite differences.
    """

    sensitivities: Dict[str, Dict[str, float]]
    base_losses: Dict[str, float]
    param_names: List[str]
    delta: float

    def ranking(self, param_name: str, *, ascending: bool = True) -> List[Tuple[str, float]]:
        """Rank variants by sensitivity to a specific parameter.

        Parameters
        ----------
        param_name : str
            Which parameter to rank by.
        ascending : bool
            If True, least sensitive first.

        Returns
        -------
        list of (variant, sensitivity)
        """
        items = [
            (name, sens[param_name])
            for name, sens in self.sensitivities.items()
            if param_name in sens
        ]
        items.sort(key=lambda x: abs(x[1]), reverse=not ascending)
        return items

    def summary(self) -> str:
        """Human-readable sensitivity summary table."""
        lines = [
            f"{'Variant':<20s} {'Base Loss':>12s}"
            + "".join(f" {'d/d(' + p + ')':>14s}" for p in self.param_names),
            "-" * (34 + 15 * len(self.param_names)),
        ]
        for name in sorted(self.sensitivities.keys()):
            base = self.base_losses[name]
            sens = self.sensitivities[name]
            parts = [f"{name:<20s} {base:>12.6f}"]
            for p in self.param_names:
                parts.append(f" {sens.get(p, float('nan')):>14.6f}")
            lines.append("".join(parts))
        return "\n".join(lines)

    def to_dict(self) -> Dict[str, object]:
        """Serialize to a JSON-compatible dictionary."""
        return {
            "sensitivities": self.sensitivities,
            "base_losses": self.base_losses,
            "param_names": self.param_names,
            "delta": self.delta,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, object]) -> "SensitivityResult":
        """Deserialize from a dictionary."""
        return cls(
            sensitivities=dict(data["sensitivities"]),
            base_losses=dict(data["base_losses"]),
            param_names=list(data["param_names"]),
            delta=float(data["delta"]),
        )


def sensitivity_analysis(
    log_ratios: np.ndarray,
    rewards: np.ndarray,
    *,
    params: Optional[Dict[str, float]] = None,
    variants: Optional[Sequence[str]] = None,
    delta: float = 0.01,
    base_kwargs: Optional[Dict[str, Any]] = None,
) -> SensitivityResult:
    """Compute parameter sensitivity for each variant.

    For each parameter, computes the numerical derivative of the loss
    with respect to that parameter using central finite differences:

        sensitivity = (L(p + δ) - L(p - δ)) / (2δ)

    Parameters
    ----------
    log_ratios : (batch, group) array
        Log importance ratios.
    rewards : (batch, group) array
        Per-response rewards.
    params : dict, optional
        ``{param_name: base_value}`` to analyze.
        Defaults to ``{"clip_eps": 0.2, "kl_coeff": 0.0, "beta": 1.0}``.
    variants : sequence of str, optional
        Which variants to include.
    delta : float
        Perturbation size for finite differences.
    base_kwargs : dict, optional
        Additional kwargs passed to :func:`compare_variants`.

    Returns
    -------
    SensitivityResult
        Contains per-variant, per-parameter sensitivities.
    """
    if delta <= 0:
        raise ValueError(
            f"sensitivity_analysis: delta must be > 0, got {delta}. "
            f"A positive perturbation size is required for finite differences."
        )

    if params is None:
        params = {"clip_eps": 0.2, "kl_coeff": 0.0, "beta": 1.0}

    base_kwargs = dict(base_kwargs or {})
    param_names = list(params.keys())

    # Compute base losses
    kwargs = {**base_kwargs}
    kwargs.update(params)
    base_result = compare_variants(
        log_ratios, rewards, variants=variants, **kwargs,
    )
    base_losses = {name: r.loss for name, r in base_result.results.items()}
    variant_names = list(base_result.results.keys())

    sensitivities: Dict[str, Dict[str, float]] = {
        name: {} for name in variant_names
    }

    for pname, pval in params.items():
        # Forward perturbation
        kwargs_plus = {**base_kwargs}
        kwargs_plus.update(params)
        kwargs_plus[pname] = pval + delta

        # Backward perturbation — no artificial lower bound; parameters
        # may legitimately be negative (e.g. kl_coeff offsets).  Using the
        # true symmetric perturbation keeps the central-difference unbiased.
        kwargs_minus = {**base_kwargs}
        kwargs_minus.update(params)
        kwargs_minus[pname] = pval - delta

        result_plus = compare_variants(
            log_ratios, rewards, variants=variants, **kwargs_plus,
        )
        result_minus = compare_variants(
            log_ratios, rewards, variants=variants, **kwargs_minus,
        )

        for name in variant_names:
            loss_plus = result_plus.results[name].loss
            loss_minus = result_minus.results[name].loss
            sensitivities[name][pname] = (loss_plus - loss_minus) / (2.0 * delta)

    return SensitivityResult(
        sensitivities=sensitivities,
        base_losses=base_losses,
        param_names=param_names,
        delta=delta,
    )
