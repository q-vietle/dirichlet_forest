"""Dirichlet Forest package exposing sklearn-compatible estimators."""

from ._version import __version__
from .breiman import compute_margin_strength, mean_pairwise_error_correlation
from .ensemble import (
    DirichletMultinomialBaggingRFClassifier,
    DirichletMultinomialBaggingRFRegressor,
    DirichletWeightedRFClassifier,
    DirichletWeightedRFRegressor,
    _oob_mask_from_counts,
)
from .sampling import (
    check_random_state,
    dirichlet_multinomial_counts,
    dirichlet_weights,
    oob_mask_from_counts,
)
from .tuning import alpha_grid, alpha_upper_bound

__all__ = [
    "__version__",
    "DirichletWeightedRFClassifier",
    "DirichletWeightedRFRegressor",
    "DirichletMultinomialBaggingRFClassifier",
    "DirichletMultinomialBaggingRFRegressor",
    "alpha_grid",
    "alpha_upper_bound",
    "check_random_state",
    "dirichlet_weights",
    "dirichlet_multinomial_counts",
    "oob_mask_from_counts",
    "compute_margin_strength",
    "mean_pairwise_error_correlation",
    "_oob_mask_from_counts",
]
