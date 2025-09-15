import numpy as np
from sklearn.datasets import make_classification, make_regression
from dirichlet_forest import (
    DirichletWeightedRFClassifier,
    DirichletWeightedRFRegressor,
)

def _expand_int_sw(X, y, sw):
    sw = np.asarray(sw, dtype=int)
    idx = np.repeat(np.arange(X.shape[0]), sw)
    return X[idx], y[idx]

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
    c1.fit(X, y); c2.fit(X, y)
    np.testing.assert_allclose(c1.predict_proba(X), c2.predict_proba(X), rtol=1e-8, atol=1e-8)

def test_dw_integer_sample_weight_equivalence_classifier():
    X, y = make_classification(n_samples=80, n_features=5, n_informative=3, random_state=0)
    sw = np.random.RandomState(0).randint(0, 3, size=X.shape[0])  # {0,1,2}
    m1 = DirichletWeightedRFClassifier(n_estimators=7, alpha=1.0, random_state=0).fit(X, y, sample_weight=sw)
    X2, y2 = _expand_int_sw(X, y, sw)
    m2 = DirichletWeightedRFClassifier(n_estimators=7, alpha=1.0, random_state=0).fit(X2, y2)
    np.testing.assert_allclose(m1.predict_proba(X), m2.predict_proba(X), rtol=1e-8, atol=1e-8)

def test_dwr_regressor_smoke_and_repro():
    X, y = make_regression(n_samples=160, n_features=6, noise=0.5, random_state=0)
    r1 = DirichletWeightedRFRegressor(n_estimators=11, alpha=1.0, random_state=0).fit(X, y)
    r2 = DirichletWeightedRFRegressor(n_estimators=11, alpha=1.0, random_state=0).fit(X, y)
    pred = r1.predict(X)
    assert pred.shape == (X.shape[0],)
    np.testing.assert_allclose(r1.predict(X), r2.predict(X), rtol=1e-8, atol=1e-8)

def test_dwr_integer_sample_weight_equivalence_regressor():
    X, y = make_regression(n_samples=90, n_features=5, noise=1.0, random_state=1)
    sw = np.random.RandomState(1).randint(0, 3, size=X.shape[0])
    r1 = DirichletWeightedRFRegressor(n_estimators=9, alpha=1.0, random_state=0).fit(X, y, sample_weight=sw)
    X2, y2 = _expand_int_sw(X, y, sw)
    r2 = DirichletWeightedRFRegressor(n_estimators=9, alpha=1.0, random_state=0).fit(X2, y2)
    np.testing.assert_allclose(r1.predict(X), r2.predict(X), rtol=1e-8, atol=1e-8)
