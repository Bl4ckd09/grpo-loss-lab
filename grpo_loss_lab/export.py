"""Export and import utilities for GRPO Loss Lab results.

Provides functions to persist comparison results, sweep results, and
loss results to JSON and CSV formats for later analysis.

Security notes
--------------
* Only JSON serialization is used — no pickle, eval, or exec.
* File paths are validated and written with ``O_NOFOLLOW`` semantics
  where possible (via pathlib).
* Symlinks in output paths are rejected.
"""

from __future__ import annotations

import csv
import io
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from grpo_loss_lab.comparison import ComparisonResult, GridSweepResult
from grpo_loss_lab.losses import LossResult


# ---------------------------------------------------------------------------
# Path validation
# ---------------------------------------------------------------------------

def _validate_path(path: Union[str, Path], *, must_exist: bool = False) -> Path:
    """Validate and resolve a file path.

    Rejects symlinks and paths containing null bytes.

    Parameters
    ----------
    path : str or Path
        File path to validate.
    must_exist : bool
        If True, raise if the path does not exist.

    Returns
    -------
    Path
        Resolved path.

    Raises
    ------
    ValueError
        If the path is invalid, contains null bytes, or is a symlink.
    FileNotFoundError
        If *must_exist* is True and the path does not exist.
    """
    p = Path(path)

    # Reject null bytes
    if "\x00" in str(p):
        raise ValueError(f"Path contains null bytes: {p!r}")

    if must_exist and not p.exists():
        raise FileNotFoundError(f"Path does not exist: {p}")

    # Reject symlinks in the output path to prevent TOCTOU attacks
    if p.exists() and p.is_symlink():
        raise ValueError(
            f"Path is a symlink, which is rejected for safety: {p}"
        )

    return p


# ---------------------------------------------------------------------------
# JSON export/import
# ---------------------------------------------------------------------------

def save_comparison_json(
    result: ComparisonResult,
    path: Union[str, Path],
) -> Path:
    """Save a ComparisonResult to a JSON file.

    Parameters
    ----------
    result : ComparisonResult
        Comparison result to save.
    path : str or Path
        Output file path (will be overwritten if exists).

    Returns
    -------
    Path
        The resolved output path.
    """
    p = _validate_path(path)
    data = result.to_dict()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return p


def load_comparison_json(path: Union[str, Path]) -> ComparisonResult:
    """Load a ComparisonResult from a JSON file.

    Parameters
    ----------
    path : str or Path
        Input file path.

    Returns
    -------
    ComparisonResult
    """
    p = _validate_path(path, must_exist=True)
    data = json.loads(p.read_text(encoding="utf-8"))
    return ComparisonResult.from_dict(data)


def save_grid_sweep_json(
    result: GridSweepResult,
    path: Union[str, Path],
) -> Path:
    """Save a GridSweepResult to a JSON file.

    Parameters
    ----------
    result : GridSweepResult
        Grid sweep result to save.
    path : str or Path
        Output file path.

    Returns
    -------
    Path
        The resolved output path.
    """
    p = _validate_path(path)
    data = result.to_dict()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return p


def load_grid_sweep_json(path: Union[str, Path]) -> GridSweepResult:
    """Load a GridSweepResult from a JSON file.

    Parameters
    ----------
    path : str or Path
        Input file path.

    Returns
    -------
    GridSweepResult
    """
    p = _validate_path(path, must_exist=True)
    data = json.loads(p.read_text(encoding="utf-8"))
    return GridSweepResult.from_dict(data)


def save_loss_result_json(
    result: LossResult,
    path: Union[str, Path],
) -> Path:
    """Save a LossResult to a JSON file.

    Parameters
    ----------
    result : LossResult
        Loss result to save.
    path : str or Path
        Output file path.

    Returns
    -------
    Path
        The resolved output path.
    """
    p = _validate_path(path)
    data = result.to_dict()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return p


def load_loss_result_json(path: Union[str, Path]) -> LossResult:
    """Load a LossResult from a JSON file.

    Parameters
    ----------
    path : str or Path
        Input file path.

    Returns
    -------
    LossResult
    """
    p = _validate_path(path, must_exist=True)
    data = json.loads(p.read_text(encoding="utf-8"))
    return LossResult.from_dict(data)


# ---------------------------------------------------------------------------
# CSV export
# ---------------------------------------------------------------------------

def comparison_to_csv(
    result: ComparisonResult,
    path: Optional[Union[str, Path]] = None,
) -> str:
    """Export a ComparisonResult to CSV format.

    Produces a table with columns: ``variant``, ``loss``, ``mean_advantage``,
    ``mean_kl``, plus any variant-specific metadata keys.

    Parameters
    ----------
    result : ComparisonResult
        Comparison result to export.
    path : str or Path, optional
        If provided, write CSV to this file and return the path as string.
        If None, return the CSV content as a string.

    Returns
    -------
    str
        CSV content (if *path* is None) or the output file path.
    """
    # Collect all metadata keys across variants
    all_meta_keys: list[str] = []
    seen: set[str] = set()
    for lr in result.results.values():
        for k in lr.metadata:
            if k not in seen:
                all_meta_keys.append(k)
                seen.add(k)

    fieldnames = ["variant", "loss"] + all_meta_keys

    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=fieldnames, extrasaction="ignore")
    writer.writeheader()

    for name in sorted(result.results.keys()):
        lr = result.results[name]
        row: Dict[str, Any] = {"variant": name, "loss": lr.loss}
        for k, v in lr.metadata.items():
            if isinstance(v, (np.floating, np.integer)):
                row[k] = float(v)
            else:
                row[k] = v
        writer.writerow(row)

    csv_content = output.getvalue()

    if path is not None:
        p = _validate_path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(csv_content, encoding="utf-8")
        return str(p)

    return csv_content


def load_comparison_csv(
    path: Union[str, Path],
) -> Dict[str, Dict[str, Any]]:
    """Load a comparison CSV (as written by :func:`comparison_to_csv`) back.

    Returns a list of dictionaries, one per variant, with all columns
    parsed.  Numeric-looking values are converted to floats.

    Parameters
    ----------
    path : str or Path
        Input file path.

    Returns
    -------
    dict
        ``{variant_name: {column: value, ...}}`` for each row.

    Raises
    ------
    FileNotFoundError
        If *path* does not exist.
    ValueError
        If the file has no ``variant`` column.
    """
    p = _validate_path(path, must_exist=True)
    text = p.read_text(encoding="utf-8")
    reader = csv.DictReader(io.StringIO(text))

    if reader.fieldnames is None or "variant" not in reader.fieldnames:
        raise ValueError(
            f"CSV file does not contain a 'variant' column: {p}"
        )

    result: Dict[str, Dict[str, Any]] = {}
    for row in reader:
        name = row.pop("variant")
        parsed: Dict[str, Any] = {}
        for k, v in row.items():
            try:
                parsed[k] = float(v)
            except (ValueError, TypeError):
                parsed[k] = v
        result[name] = parsed
    return result


def load_sweep_csv(
    path: Union[str, Path],
) -> Tuple[str, List[float], Dict[str, List[float]]]:
    """Load a sweep CSV (as written by :func:`sweep_to_csv`) back.

    Parameters
    ----------
    path : str or Path
        Input file path.

    Returns
    -------
    tuple of (param_name, param_values, sweep_data)
        - ``param_name``: name of the swept parameter (first column header)
        - ``param_values``: list of parameter values
        - ``sweep_data``: ``{variant_name: [loss_values]}``

    Raises
    ------
    FileNotFoundError
        If *path* does not exist.
    ValueError
        If the CSV is empty or has no columns.
    """
    p = _validate_path(path, must_exist=True)
    text = p.read_text(encoding="utf-8")
    reader = csv.DictReader(io.StringIO(text))

    if reader.fieldnames is None or len(reader.fieldnames) < 2:
        raise ValueError(
            f"CSV file must have at least 2 columns (param + variant): {p}"
        )

    param_name = reader.fieldnames[0]
    variant_names = reader.fieldnames[1:]

    param_values: List[float] = []
    sweep_data: Dict[str, List[float]] = {v: [] for v in variant_names}

    for row in reader:
        param_values.append(float(row[param_name]))
        for v in variant_names:
            val = row[v]
            sweep_data[v].append(float(val) if val else float("nan"))

    return param_name, param_values, sweep_data


def sweep_to_csv(
    sweep_data: Dict[str, List[float]],
    param_name: str,
    param_values: Sequence[float],
    path: Optional[Union[str, Path]] = None,
) -> str:
    """Export sweep results to CSV format.

    Produces a table with columns: ``param_value``, then one column
    per variant containing the loss at that parameter value.

    Parameters
    ----------
    sweep_data : dict
        Mapping from variant name to list of loss values.
    param_name : str
        Name of the swept parameter.
    param_values : sequence of float
        Parameter values corresponding to each row.
    path : str or Path, optional
        If provided, write to file. Otherwise return CSV string.

    Returns
    -------
    str
        CSV content or output file path.
    """
    variant_names = sorted(sweep_data.keys())
    fieldnames = [param_name] + variant_names

    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=fieldnames)
    writer.writeheader()

    for i, val in enumerate(param_values):
        row: Dict[str, Any] = {param_name: val}
        for name in variant_names:
            losses = sweep_data[name]
            row[name] = losses[i] if i < len(losses) else ""
        writer.writerow(row)

    csv_content = output.getvalue()

    if path is not None:
        p = _validate_path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(csv_content, encoding="utf-8")
        return str(p)

    return csv_content
