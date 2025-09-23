# Dirichlet Forest

This repository provides two scikit-learn compatible random forest variants that use Dirichlet-based resampling: Dirichlet-Weighted Random Forest (DW-RF) and Dirichlet-Multinomial Bagging Random Forest (DM-RF).

## Environment Setup

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e '.[dev,test]'
```

To install directly from GitHub without cloning locally, run:

```bash
python -m pip install git+https://github.com/q-vietle/dirichlet_forest.git
```

## Running the Algorithms

### Dirichlet-Weighted Random Forest

```python
from sklearn.datasets import make_classification
from dirichlet_forest import DirichletWeightedRFClassifier

X, y = make_classification(random_state=0)

model = DirichletWeightedRFClassifier(
    n_estimators=200,
    alpha=1.0,
    max_features="sqrt",
    random_state=0,
)
model.fit(X, y)
proba = model.predict_proba(X)
```

### Dirichlet-Multinomial Bagging Random Forest

```python
from sklearn.datasets import make_classification
from dirichlet_forest import DirichletMultinomialBaggingRFClassifier

X, y = make_classification(random_state=0)

model = DirichletMultinomialBaggingRFClassifier(
    n_estimators=200,
    alpha=0.5,
    max_features="sqrt",
    random_state=0,
    oob_score=True,
)
model.fit(X, y)
oob_score = model.oob_score_
```

Both estimators expose the standard scikit-learn API: `fit`, `predict`, `predict_proba`, and `feature_importances_`. They accept non-negative `sample_weight` during fitting and honour `n_jobs` for parallel tree training.

Leaving both `max_features` and `mtry` unset makes the classifiers behave like `sklearn.ensemble.RandomForestClassifier` (`max_features="sqrt"`) and the regressors like `RandomForestRegressor` (`max_features=1.0`).

## Tests

```bash
pytest
```

The scikit-learn compatibility checks can be run separately with:

```bash
pytest tests/test_estimator_checks.py
```
