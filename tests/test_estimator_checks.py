import pytest
from sklearn.utils.estimator_checks import parametrize_with_checks
from dirichlet_forest import (
    DirichletWeightedRFClassifier,
    DirichletMultinomialBaggingRFClassifier,
)

@parametrize_with_checks([
    DirichletWeightedRFClassifier(n_estimators=3, random_state=0),
    DirichletMultinomialBaggingRFClassifier(n_estimators=3, random_state=0),
])
def test_sklearn_estimator_checks(estimator, check):
    check(estimator)
