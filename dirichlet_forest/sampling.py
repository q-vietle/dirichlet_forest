"""Sampling primitives used by Dirichlet Forest estimators."""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np


__all__ = [
    "check_random_state",
    "dirichlet_multinomial_counts",
    "dirichlet_weights",
    "oob_mask_from_counts",
]


def check_random_state(random_state=None) -> np.random.RandomState:
    """Return a ``np.random.RandomState`` seeded from ``random_state``."""

    if random_state is None or isinstance(random_state, (int, np.integer)):
        return np.random.RandomState(random_state)
    if isinstance(random_state, np.random.RandomState):
        return random_state
    if isinstance(random_state, np.random.Generator):
        seed = random_state.integers(0, 2**31 - 1, dtype=np.int64)
        return np.random.RandomState(int(seed))
    raise TypeError(
        "random_state must be None, an int, RandomState, or Generator; "
        f"got {type(random_state)!r}"
    )


def dirichlet_weights(
    n_samples: int,
    alpha: float,
    random_state=None,
    *,
    normalize_to_n: bool = True,
) -> np.ndarray:
    """Draw Dirichlet weights of length ``n_samples`` with concentration ``alpha``."""

    rng = check_random_state(random_state)
    weights = rng.dirichlet(np.full(n_samples, float(alpha)))
    return weights * n_samples if normalize_to_n else weights


def dirichlet_multinomial_counts(
    n_samples: int,
    alpha: float,
    random_state=None,
) -> np.ndarray:
    """Draw counts from the Dirichlet–Multinomial distribution."""

    rng = check_random_state(random_state)
    p = rng.dirichlet(np.full(n_samples, float(alpha)))
    return rng.multinomial(n_samples, p).astype(int, copy=False)


def oob_mask_from_counts(sample_counts_list: Sequence[Sequence[int]], n_samples: int) -> np.ndarray:
    """Return a boolean OOB mask (T, n_samples) derived from per-tree sample counts."""

    T = len(sample_counts_list)
    mask = np.zeros((T, n_samples), dtype=bool)
    for k, counts in enumerate(sample_counts_list):
        mask[k] = np.asarray(counts) == 0
    return mask
