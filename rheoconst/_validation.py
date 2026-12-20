"""Pure-NumPy internal validation helpers for :mod:`rheoconst`."""

from __future__ import annotations

import math

import numpy as np


def as_real_float(value, name: str, *, positive: bool = False, non_negative: bool = False) -> float:
    """Convert scalar ``value`` to a finite Python ``float``, rejecting booleans and complex inputs."""
    if isinstance(value, (bool, np.bool_, complex, np.complexfloating)):
        raise ValueError(f"{name} must be a real finite number")
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a real finite number") from exc
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite")
    if positive and out <= 0.0:
        raise ValueError(f"{name} must be positive")
    if non_negative and out < 0.0:
        raise ValueError(f"{name} must be non-negative")
    return out + 0.0


def as_int_param(value, name: str, *, min_value: int | None = None) -> int:
    """Validate an integer parameter, rejecting booleans and non-integers."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    out = int(value)
    if min_value is not None and out < min_value:
        raise ValueError(f"{name} must be >= {min_value}")
    return out


def as_real_array(
    value,
    name: str,
    *,
    positive: bool = False,
    non_negative: bool = False,
    ndim: int | None = None,
    shape: tuple[int, ...] | None = None,
    min_size: int | None = None,
    strictly_increasing: bool = False,
) -> np.ndarray:
    """Convert ``value`` to a finite float ``ndarray`` with optional domain and shape checks."""
    arr = np.asarray(value)
    if arr.dtype == bool or np.iscomplexobj(arr):
        raise ValueError(f"{name} must contain real finite numbers")
    arr = arr.astype(float, copy=False)
    if shape is not None and arr.shape != shape:
        raise ValueError(f"{name} must have shape {shape}")
    if ndim is not None and arr.ndim != ndim:
        raise ValueError(f"{name} must be a {ndim}D array")
    if min_size is not None and arr.size < min_size:
        raise ValueError(f"{name} must have at least {min_size} elements")
    if np.any(~np.isfinite(arr)):
        raise ValueError(f"{name} must be finite")
    if positive and np.any(arr <= 0.0):
        raise ValueError(f"{name} must be positive")
    if non_negative and np.any(arr < 0.0):
        raise ValueError(f"{name} must be non-negative")
    if strictly_increasing and np.any(np.diff(arr) <= 0.0):
        raise ValueError(f"{name} must be strictly increasing")
    return arr
