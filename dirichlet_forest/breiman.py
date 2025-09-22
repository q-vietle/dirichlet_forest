"""Breiman-style diagnostics for random forests."""

from __future__ import annotations

from itertools import combinations

import numpy as np

__all__ = ["compute_margin_strength", "mean_pairwise_error_correlation"]


def compute_margin_strength(y_true, proba_avg):
    """Return the per-sample margin and its mean strength."""
    y_true = np.asarray(y_true).astype(int, copy=False)
    proba = np.asarray(proba_avg)
    n, _ = proba.shape
    p_true = proba[np.arange(n), y_true]
    proba_other = proba.copy()
    proba_other[np.arange(n), y_true] = -np.inf
    p_max_other = proba_other.max(axis=1)
    margins = p_true - p_max_other
    return margins

def mean_pairwise_error_correlation(preds_tree, y_true, mask=None):
    """Mean pairwise correlation of tree error indicators."""
    y_true = np.asarray(y_true)
    preds_tree = np.asarray(preds_tree)
    T, n = preds_tree.shape
    if mask is None:
        mask = np.ones_like(preds_tree, dtype=bool)
    errors = (preds_tree != y_true) & mask
    valid = mask.sum(axis=0) >= 2
    errors = errors[:, valid]
    mask = mask[:, valid]
    if errors.size == 0:
        return np.nan
    correlations = []
    for k, l in combinations(range(T), 2):
        both = mask[k] & mask[l]
        if both.sum() < 2:
            continue
        x = errors[k, both].astype(float)
        y = errors[l, both].astype(float)
        if x.var() == 0 or y.var() == 0:
            continue
        correlations.append(np.corrcoef(x, y)[0, 1])
    return float(np.mean(correlations)) if correlations else np.nan
