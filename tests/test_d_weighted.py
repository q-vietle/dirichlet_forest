import numpy as np
import pytest
from sklearn.datasets import make_classification, make_regression

from dirichlet_forest import (
    DirichletWeightedRFClassifier,
    DirichletWeightedRFRegressor,
)


# Unpruned trees that see every row reproduce the training labels exactly, whatever the weights are.
# Tests that compare two fits therefore predict rows the model has not seen.
def new_rows(n_features):
    return np.random.default_rng(0).normal(size=(300, n_features))


def test_dw_smoke():
    X, y = make_classification(n_samples=200, n_features=8, n_informative=5, random_state=0)
    clf = DirichletWeightedRFClassifier(n_estimators=10, alpha=1.0, random_state=0)
    clf.fit(X, y)
    y_pred = clf.predict(X)
    assert y_pred.shape == y.shape
    proba = clf.predict_proba(X)
    assert proba.shape == (X.shape[0], len(np.unique(y)))
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, rtol=1e-6, atol=1e-6)


def test_dw_reproducible():
    X, y = make_classification(n_samples=150, n_features=6, n_informative=4, random_state=1)
    c1 = DirichletWeightedRFClassifier(n_estimators=7, alpha=0.7, random_state=42)
    c2 = DirichletWeightedRFClassifier(n_estimators=7, alpha=0.7, random_state=42)
    c3 = DirichletWeightedRFClassifier(n_estimators=7, alpha=0.7, random_state=43)
    new = new_rows(6)
    p1, p2, p3 = (c.fit(X, y).predict_proba(new) for c in (c1, c2, c3))
    np.testing.assert_allclose(p1, p2, rtol=1e-8, atol=1e-8)
    assert not np.allclose(p1, p3)


@pytest.mark.parametrize("n_jobs", [2, -1])
def test_dw_parallel_matches_serial(n_jobs):
    X, y = make_classification(n_samples=150, n_features=6, n_informative=4, random_state=1)
    serial = DirichletWeightedRFClassifier(n_estimators=12, random_state=0).fit(X, y)
    parallel = DirichletWeightedRFClassifier(n_estimators=12, random_state=0, n_jobs=n_jobs).fit(X, y)
    np.testing.assert_array_equal(serial.predict_proba(new_rows(6)), parallel.predict_proba(new_rows(6)))


def test_dw_uniform_sample_weight_matches_unweighted():
    X, y = make_classification(n_samples=120, n_features=6, n_informative=4, random_state=0)
    sw = np.ones(X.shape[0], dtype=float)
    clf1 = DirichletWeightedRFClassifier(n_estimators=9, alpha=0.5, random_state=0).fit(X, y)
    clf2 = DirichletWeightedRFClassifier(n_estimators=9, alpha=0.5, random_state=0).fit(
        X, y, sample_weight=sw
    )
    np.testing.assert_allclose(clf1.predict_proba(new_rows(6)), clf2.predict_proba(new_rows(6)), rtol=1e-8, atol=1e-8)


def test_dw_handles_float_sample_weight():
    X, y = make_classification(n_samples=140, n_features=7, n_informative=4, random_state=1)
    rng = np.random.RandomState(1)
    sw = rng.random_sample(X.shape[0])
    sw[sw < 0.15] = 0.0
    clf = DirichletWeightedRFClassifier(n_estimators=6, alpha=0.8, random_state=0)
    clf.fit(X, y, sample_weight=sw)
    proba = clf.predict_proba(X)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, rtol=1e-6, atol=1e-6)


def test_dwr_regressor_smoke_and_repro():
    X, y = make_regression(n_samples=160, n_features=6, noise=0.5, random_state=0)
    r1 = DirichletWeightedRFRegressor(n_estimators=11, alpha=1.0, random_state=0).fit(X, y)
    r2 = DirichletWeightedRFRegressor(n_estimators=11, alpha=1.0, random_state=0).fit(X, y)
    r3 = DirichletWeightedRFRegressor(n_estimators=11, alpha=1.0, random_state=1).fit(X, y)
    pred = r1.predict(X)
    assert pred.shape == (X.shape[0],)
    new = new_rows(6)
    np.testing.assert_allclose(r1.predict(new), r2.predict(new), rtol=1e-8, atol=1e-8)
    assert not np.allclose(r1.predict(new), r3.predict(new))


def test_dwr_uniform_sample_weight_matches_unweighted():
    X, y = make_regression(n_samples=110, n_features=6, noise=1.0, random_state=2)
    sw = np.ones(X.shape[0], dtype=float)
    r1 = DirichletWeightedRFRegressor(n_estimators=8, alpha=0.7, random_state=0).fit(X, y)
    r2 = DirichletWeightedRFRegressor(n_estimators=8, alpha=0.7, random_state=0).fit(
        X, y, sample_weight=sw
    )
    np.testing.assert_allclose(r1.predict(new_rows(6)), r2.predict(new_rows(6)), rtol=1e-8, atol=1e-8)


def test_dwr_handles_float_sample_weight():
    X, y = make_regression(n_samples=150, n_features=8, noise=0.5, random_state=0)
    rng = np.random.RandomState(3)
    sw = rng.random_sample(X.shape[0])
    sw[sw < 0.1] = 0.0
    reg = DirichletWeightedRFRegressor(n_estimators=6, alpha=1.2, random_state=0)
    reg.fit(X, y, sample_weight=sw)
    pred = reg.predict(X)
    assert pred.shape == (X.shape[0],)


def test_dw_defaults_match_random_forest_classifier_regressor():
    clf = DirichletWeightedRFClassifier()
    assert clf.max_features is None
    assert clf.mtry is None
    assert clf._resolved_max_features() == "sqrt"

    reg = DirichletWeightedRFRegressor()
    assert reg.max_features is None
    assert reg.mtry is None
    assert reg._resolved_max_features() == 1.0


def test_dw_mtry_alias_and_conflict():
    X, y = make_classification(n_samples=60, n_features=5, n_informative=3, random_state=0)
    clf = DirichletWeightedRFClassifier(n_estimators=5, alpha=1.0, mtry=2, random_state=0)
    assert clf.max_features is None
    assert clf.mtry == 2
    assert clf._resolved_max_features() == 2

    reg = DirichletWeightedRFRegressor(n_estimators=5, alpha=1.0, mtry=3, random_state=0)
    assert reg.max_features is None
    assert reg.mtry == 3
    assert reg._resolved_max_features() == 3

    with pytest.raises(ValueError):
        DirichletWeightedRFClassifier(max_features=2, mtry=3)
