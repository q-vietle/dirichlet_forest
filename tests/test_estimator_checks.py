from sklearn.utils.estimator_checks import parametrize_with_checks

from dirichlet_forest import (
    DirichletMultinomialBaggingRFClassifier,
    DirichletMultinomialBaggingRFRegressor,
    DirichletWeightedRFClassifier,
    DirichletWeightedRFRegressor,
)


@parametrize_with_checks([
    DirichletWeightedRFClassifier(n_estimators=3, random_state=0),
    DirichletMultinomialBaggingRFClassifier(n_estimators=3, random_state=0),
    DirichletWeightedRFRegressor(n_estimators=3, random_state=0),
    # check_regressors_train sets any attribute called alpha to 0.01, so a few rows fill each bag
    # and the fit needs more trees to reach the score the check asks for.
    DirichletMultinomialBaggingRFRegressor(n_estimators=50, random_state=0),
])
def test_sklearn_estimator_checks(estimator, check):
    check(estimator)
