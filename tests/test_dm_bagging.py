import numpy as np
import pytest
from sklearn.datasets import make_classification, make_regression
from dirichlet_forest import (
    DirichletMultinomialBaggingRFClassifier,
    DirichletMultinomialBaggingRFRegressor,
)

def _expand_int_sw(X, y, sw):
    sw = np.asarray(sw, dtype=int)
    idx = np.repeat(np.arange(X.shape[0]), sw)
    return X[idx], y[idx]

def test_dm_smoke():
    X, y = make_classification(n_samples=200, n_features=8, n_informative=5, random_state=0)
    clf = DirichletMultinomialBaggingRFClassifier(n_estimators=10, alpha=1.0, random_state=0)
    clf.fit(X, y)
    y_pred = clf.predict(X)
    assert y_pred.shape == y.shape
    proba = clf.predict_proba(X)
    assert proba.shape == (X.shape[0], len(np.unique(y)))
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, rtol=1e-6, atol=1e-6)

def test_dm_reproducible():
    X, y = make_classification(n_samples=150, n_features=6, n_informative=4, random_state=1)
    c1 = DirichletMultinomialBaggingRFClassifier(n_estimators=7, alpha=0.7, random_state=42)
    c2 = DirichletMultinomialBaggingRFClassifier(n_estimators=7, alpha=0.7, random_state=42)
    c1.fit(X, y); c2.fit(X, y)
    p1 = c1.predict_proba(X); p2 = c2.predict_proba(X)
    np.testing.assert_allclose(p1, p2, rtol=1e-8, atol=1e-8)

def test_dm_oob_classifier_enabled():
    X, y = make_classification(n_samples=220, n_features=8, n_informative=5, random_state=0)
    clf = DirichletMultinomialBaggingRFClassifier(n_estimators=120, alpha=1.0, random_state=0, oob_score=True)
    clf.fit(X, y)  
    assert hasattr(clf, "oob_score_")
    assert hasattr(clf, "oob_decision_function_")
    oob_df = clf.oob_decision_function_
    assert np.isfinite(oob_df).any()
    assert 0.0 <= clf.oob_score_ <= 1.0

def test_dm_oob_raises_on_integer_sw():
    X, y = make_classification(n_samples=120, n_features=6, n_informative=4, random_state=0)
    sw = np.ones(X.shape[0], dtype=int)
    clf = DirichletMultinomialBaggingRFClassifier(n_estimators=20, alpha=1.0, random_state=0, oob_score=True)
    with pytest.raises(ValueError):
        clf.fit(X, y, sample_weight=sw)

def test_dm_integer_sample_weight_equivalence_classifier():
    X, y = make_classification(n_samples=90, n_features=5, n_informative=3, random_state=1)
    sw = np.random.RandomState(2).randint(0, 3, size=X.shape[0])
    c1 = DirichletMultinomialBaggingRFClassifier(n_estimators=9, alpha=1.0, random_state=0).fit(X, y, sample_weight=sw)
    X2, y2 = _expand_int_sw(X, y, sw)
    c2 = DirichletMultinomialBaggingRFClassifier(n_estimators=9, alpha=1.0, random_state=0).fit(X2, y2)
    np.testing.assert_allclose(c1.predict_proba(X), c2.predict_proba(X), rtol=1e-8, atol=1e-8)

def test_dmr_regressor_smoke_repro_and_oob():
    X, y = make_regression(n_samples=200, n_features=8, noise=1.0, random_state=0)
    r1 = DirichletMultinomialBaggingRFRegressor(n_estimators=15, alpha=1.0, random_state=0).fit(X, y)
    r2 = DirichletMultinomialBaggingRFRegressor(n_estimators=15, alpha=1.0, random_state=0).fit(X, y)
    np.testing.assert_allclose(r1.predict(X), r2.predict(X), rtol=1e-8, atol=1e-8)

    r3 = DirichletMultinomialBaggingRFRegressor(n_estimators=120, alpha=1.0, random_state=0, oob_score=True).fit(X, y)
    assert hasattr(r3, "oob_score_")
    assert hasattr(r3, "oob_prediction_")
    assert np.isfinite(r3.oob_prediction_).any()
