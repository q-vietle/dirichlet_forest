"""Search range for the concentration parameter ``alpha``."""

from __future__ import annotations

import numpy as np

__all__ = ["alpha_upper_bound", "alpha_grid"]


def alpha_upper_bound(n_samples: int, eps: float = 0.01) -> float:
    """Value of ``alpha`` from which Dirichlet weights are, on average, within ``eps`` of equal weights.

    For ``p ~ Dirichlet(alpha, ..., alpha)`` of length ``n`` and equal weights ``u = (1/n, ..., 1/n)``,

        E ||p - u||^2 = (n - 1) / (n (n alpha + 1)),

    so ``E ||p - u|| <= eps`` whenever ``alpha >= (n - 1) / (n^2 eps^2) - 1 / n``. Equal weights turn a
    Dirichlet-multinomial bag into an ordinary bootstrap bag, so this value is a natural upper end for a search.
    The distance is Euclidean and not relative to ``n``: with ``eps = 0.01`` the bound is about ``10000 / n``. For
    large ``n`` use a smaller ``eps`` if the best ``alpha`` sits at the upper end.
    """

    n = int(n_samples)
    if n < 2:
        raise ValueError("n_samples must be at least 2")
    if not eps > 0:
        raise ValueError("eps must be positive")
    return max((n - 1) / (n * n * eps * eps) - 1.0 / n, float(np.finfo(float).eps))


def alpha_grid(n_samples: int, num: int = 12, eps: float = 0.01, min_total: float = 1.0) -> np.ndarray:
    """Return ``num`` increasing values of ``alpha``, evenly spaced on the log scale.

    Parameters
    ----------
    n_samples : int
        Number of training rows in one fit. In cross-validation this is the size of a training fold.
    num : int
        Number of values.
    eps : float
        Tolerance passed to :func:`alpha_upper_bound`, which gives the largest value.
    min_total : float
        Smallest total concentration ``n_samples * alpha``. With the default of 1, a few rows carry most of the
        weight of a tree. Totals near 0.01 can underflow to an undefined weight vector.
    """

    if int(num) < 1:
        raise ValueError("num must be at least 1")
    if not min_total > 0:
        raise ValueError("min_total must be positive")
    upper = alpha_upper_bound(n_samples, eps)
    lower = min(min_total / int(n_samples), upper)
    grid = np.geomspace(lower, upper, num=int(num))
    grid[-1] = upper
    return np.unique(grid)
