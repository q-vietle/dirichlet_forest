# Dirichlet Forest

Dirichlet Forest provides two scikit-learn compatible random forest variants that replace the
classical bootstrap with Dirichlet-based resampling schemes:

- **Dirichlet-Weighted Random Forest (DW-RF)** — draws a Dirichlet weight vector for each tree and
  fits a CART with those weights.
- **Dirichlet-Multinomial Bagging Random Forest (DM-RF)** — samples counts from a
  Dirichlet–Multinomial distribution, preserving the original sample size while inducing additional
  diversity across the ensemble.

The implementations follow the scikit-learn estimator API, support arbitrary non-negative
`sample_weight`, and expose diagnostics such as per-tree strength and error correlation.

## Installation

```bash
python -m pip install --upgrade pip
pip install dirichlet-forest
```

For development work inside this repository:

```bash
pip install -e .[dev,test]
```

## Quick Start

```python
from sklearn.datasets import make_classification
from dirichlet_forest import (
    DirichletWeightedRFClassifier,
    DirichletMultinomialBaggingRFClassifier,
)

X, y = make_classification(random_state=0)

dw = DirichletWeightedRFClassifier(n_estimators=200, alpha=1.0, max_features="sqrt", random_state=0)
dw.fit(X, y)
print(dw.predict_proba(X)[:3])

# Dirichlet–Multinomial bagging with out-of-bag evaluation
DM_ALPHA = 0.5
dm = DirichletMultinomialBaggingRFClassifier(
    n_estimators=200,
    alpha=DM_ALPHA,
    max_features="sqrt",
    random_state=0,
    oob_score=True,
)
dm.fit(X, y)
print(dm.oob_score_)
```

Both estimators expose the familiar `fit`, `predict`, `predict_proba`, and `feature_importances_`
methods. Setting `n_jobs` enables multi-threaded fitting just like scikit-learn's native forests.

## Sample-Weight Behaviour

Passing a non-negative `sample_weight` alters the Dirichlet concentration so that higher-weight
samples are emphasised across the ensemble while zero-weight samples are ignored. Uniform weights
produce the same model as the unweighted fit.

## Diagnostics Helpers

```python
from dirichlet_forest import compute_margin_strength, mean_pairwise_error_correlation

margins, strength = compute_margin_strength(y_true, forest.predict_proba(X))
correlation = mean_pairwise_error_correlation(per_tree_predictions, y_true)
```

These utilities mirror the metrics discussed in Breiman's random forest analysis and work with any
array-like of per-tree predictions.

## Testing

After installing with the development extras run:

```bash
pytest
```

The default test suite exercises estimator smoke tests, sample-weight handling, and import
plumbing. For the comprehensive (and slower) scikit-learn validation checks execute:

```bash
pytest tests/test_estimator_checks.py
```

## Packaging Notes

- Project metadata lives in `pyproject.toml`; update `dirichlet_forest/_version.py` before a release.
- Build wheels and source distributions via `python -m build`.

## License

Released under the MIT License. See [`LICENSE`](LICENSE).

## Citation

If this package contributes to academic work please cite the accompanying paper once released.
