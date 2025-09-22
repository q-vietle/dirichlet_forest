import numpy as np
from sklearn.datasets import make_classification, make_regression

from dirichlet_forest import (
    DirichletWeightedRFClassifier,
    DirichletWeightedRFRegressor,
)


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
    c1.fit(X, y)
    c2.fit(X, y)
    np.testing.assert_allclose(c1.predict_proba(X), c2.predict_proba(X), rtol=1e-8, atol=1e-8)


def test_dw_uniform_sample_weight_matches_unweighted():
    X, y = make_classification(n_samples=120, n_features=6, n_informative=4, random_state=0)
    sw = np.ones(X.shape[0], dtype=float)
    clf1 = DirichletWeightedRFClassifier(n_estimators=9, alpha=0.5, random_state=0).fit(X, y)
    clf2 = DirichletWeightedRFClassifier(n_estimators=9, alpha=0.5, random_state=0).fit(
        X, y, sample_weight=sw
    )
    np.testing.assert_allclose(clf1.predict_proba(X), clf2.predict_proba(X), rtol=1e-8, atol=1e-8)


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
    pred = r1.predict(X)
    assert pred.shape == (X.shape[0],)
    np.testing.assert_allclose(r1.predict(X), r2.predict(X), rtol=1e-8, atol=1e-8)


def test_dwr_uniform_sample_weight_matches_unweighted():
    X, y = make_regression(n_samples=110, n_features=6, noise=1.0, random_state=2)
    sw = np.ones(X.shape[0], dtype=float)
    r1 = DirichletWeightedRFRegressor(n_estimators=8, alpha=0.7, random_state=0).fit(X, y)
    r2 = DirichletWeightedRFRegressor(n_estimators=8, alpha=0.7, random_state=0).fit(
        X, y, sample_weight=sw
    )
    np.testing.assert_allclose(r1.predict(X), r2.predict(X), rtol=1e-8, atol=1e-8)


def test_dwr_handles_float_sample_weight():
    X, y = make_regression(n_samples=150, n_features=8, noise=0.5, random_state=0)
    rng = np.random.RandomState(3)
    sw = rng.random_sample(X.shape[0])
    sw[sw < 0.1] = 0.0
    reg = DirichletWeightedRFRegressor(n_estimators=6, alpha=1.2, random_state=0)
    reg.fit(X, y, sample_weight=sw)
    pred = reg.predict(X)
    assert pred.shape == (X.shape[0],)
