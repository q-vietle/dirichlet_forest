"""Internal helper utilities shared across Dirichlet Forest estimators."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

__all__ = [
    "is_int_like_nonneg",
    "has_duplicate_rows",
    "prepare_sample_indices",
    "resolve_alpha_vector",
    "adjust_dirichlet_params",
]


def is_int_like_nonneg(weights) -> bool:
    """Return True if the 1-D array ``weights`` is integer-like and non-negative."""

    arr = np.asarray(weights, dtype=float)
    if arr.ndim != 1:
        return False
    if np.any(arr < 0):
        return False
    return np.allclose(arr, np.round(arr))


def has_duplicate_rows(X) -> bool:
    """Best-effort duplicate-row detector (falls back to False if array is not hashable)."""

    try:
        _, counts = np.unique(X, axis=0, return_counts=True)
        return np.any(counts > 1)
    except Exception:
        return False


def prepare_sample_indices(
    sample_weight, n_samples: int
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Return selected row indices and associated positive ``sample_weight`` values.

    Zero-weighted samples are removed. If ``sample_weight`` is ``None`` the returned
    weight vector is also ``None``.
    """

    indices = np.arange(n_samples, dtype=int)
    if sample_weight is None:
        return indices, None

    sw = np.asarray(sample_weight, dtype=float)
    if sw.shape != (n_samples,):
        raise ValueError("sample_weight length mismatch")
    if not np.all(np.isfinite(sw)):
        raise ValueError("sample_weight must be finite")
    if np.any(sw < 0):
        raise ValueError("sample_weight must be non-negative")
    if np.all(sw == 0):
        raise ValueError("sample_weight cannot be all zeros")

    mask = sw > 0
    indices = indices[mask]
    weights_positive = sw[mask]

    if is_int_like_nonneg(weights_positive):
        repeated_indices = np.repeat(indices, weights_positive.astype(int))
        return repeated_indices, None

    weights_norm = weights_positive / weights_positive.sum()
    return indices, weights_norm


def resolve_alpha_vector(alpha, n_original: int, indices: np.ndarray) -> np.ndarray:
    """Broadcast ``alpha`` (scalar or per-sample) onto selected ``indices``."""

    if np.isscalar(alpha):
        vec = np.full(indices.shape[0], float(alpha), dtype=float)
    else:
        alpha_arr = np.asarray(alpha, dtype=float)
        if alpha_arr.shape != (n_original,):
            raise ValueError("alpha array must have length n_samples")
        vec = alpha_arr[np.asarray(indices, dtype=int)]

    if np.any(vec <= 0):
        raise ValueError("alpha must contain strictly positive values")
    return vec


def adjust_dirichlet_params(alpha_vec: np.ndarray, weight_norm: np.ndarray) -> np.ndarray:
    """Adjust Dirichlet parameters so their expectation matches ``weight_norm``.

    The returned vector preserves the total concentration (sum of ``alpha_vec``)
    while modulating the expectation to ``weight_norm``.
    """

    target_sum = alpha_vec.sum()
    adjusted = alpha_vec * weight_norm
    adjusted_sum = adjusted.sum()
    if adjusted_sum <= 0:
        raise ValueError("weight_norm must contain positive entries")
    return adjusted * (target_sum / adjusted_sum)
