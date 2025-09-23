import numpy as np
import pytest
from sklearn.datasets import make_classification, make_regression

from dirichlet_forest import (
    DirichletMultinomialBaggingRFClassifier,
    DirichletMultinomialBaggingRFRegressor,
)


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
    c1.fit(X, y)
    c2.fit(X, y)
    np.testing.assert_allclose(c1.predict_proba(X), c2.predict_proba(X), rtol=1e-8, atol=1e-8)


def test_dm_oob_classifier_enabled():
    X, y = make_classification(n_samples=220, n_features=8, n_informative=5, random_state=0)
    clf = DirichletMultinomialBaggingRFClassifier(
        n_estimators=120,
        alpha=1.0,
        random_state=0,
        oob_score=True,
    )
    clf.fit(X, y)
    assert hasattr(clf, "oob_score_")
    assert hasattr(clf, "oob_decision_function_")
    oob_df = clf.oob_decision_function_
    assert np.isfinite(oob_df).any()
    assert 0.0 <= clf.oob_score_ <= 1.0


def test_dm_uniform_sample_weight_matches_unweighted():
    X, y = make_classification(n_samples=130, n_features=6, n_informative=4, random_state=2)
    sw = np.ones(X.shape[0], dtype=float)
    c1 = DirichletMultinomialBaggingRFClassifier(n_estimators=11, alpha=0.6, random_state=0).fit(X, y)
    c2 = DirichletMultinomialBaggingRFClassifier(n_estimators=11, alpha=0.6, random_state=0).fit(
        X, y, sample_weight=sw
    )
    np.testing.assert_allclose(c1.predict_proba(X), c2.predict_proba(X), rtol=1e-8, atol=1e-8)


def test_dm_handles_float_sample_weight():
    X, y = make_classification(n_samples=160, n_features=7, n_informative=4, random_state=3)
    rng = np.random.RandomState(3)
    sw = rng.random_sample(X.shape[0])
    sw[sw < 0.2] = 0.0
    clf = DirichletMultinomialBaggingRFClassifier(n_estimators=8, alpha=0.9, random_state=0, oob_score=True)
    clf.fit(X, y, sample_weight=sw)
    proba = clf.predict_proba(X)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, rtol=1e-6, atol=1e-6)
    assert hasattr(clf, "sample_counts_")


def test_dmr_regressor_smoke_repro_and_oob():
    X, y = make_regression(n_samples=200, n_features=8, noise=1.0, random_state=0)
    r1 = DirichletMultinomialBaggingRFRegressor(n_estimators=15, alpha=1.0, random_state=0).fit(X, y)
    r2 = DirichletMultinomialBaggingRFRegressor(n_estimators=15, alpha=1.0, random_state=0).fit(X, y)
    np.testing.assert_allclose(r1.predict(X), r2.predict(X), rtol=1e-8, atol=1e-8)

    r3 = DirichletMultinomialBaggingRFRegressor(
        n_estimators=120,
        alpha=1.0,
        random_state=0,
        oob_score=True,
    ).fit(X, y)
    assert hasattr(r3, "oob_score_")
    assert hasattr(r3, "oob_prediction_")
    assert np.isfinite(r3.oob_prediction_).any()


def test_dmr_handles_float_sample_weight():
    X, y = make_regression(n_samples=180, n_features=7, noise=1.0, random_state=4)
    rng = np.random.RandomState(4)
    sw = rng.random_sample(X.shape[0])
    sw[sw < 0.25] = 0.0
    reg = DirichletMultinomialBaggingRFRegressor(n_estimators=9, alpha=1.1, random_state=0, oob_score=True)
    reg.fit(X, y, sample_weight=sw)
    pred = reg.predict(X)
    assert pred.shape == (X.shape[0],)
    assert hasattr(reg, "sample_counts_")


def test_dm_defaults_match_random_forest_classifier_regressor():
    clf = DirichletMultinomialBaggingRFClassifier()
    assert clf.max_features is None
    assert clf.mtry is None
    assert clf._resolved_max_features() == "sqrt"

    reg = DirichletMultinomialBaggingRFRegressor()
    assert reg.max_features is None
    assert reg.mtry is None
    assert reg._resolved_max_features() == 1.0


def test_dm_mtry_alias_and_conflict():
    X, y = make_classification(n_samples=80, n_features=6, n_informative=4, random_state=1)
    clf = DirichletMultinomialBaggingRFClassifier(
        n_estimators=7,
        alpha=1.0,
        mtry=3,
        random_state=0,
    )
    assert clf.max_features is None
    assert clf.mtry == 3
    assert clf._resolved_max_features() == 3

    reg = DirichletMultinomialBaggingRFRegressor(n_estimators=6, alpha=1.0, mtry=2, random_state=0)
    assert reg.max_features is None
    assert reg.mtry == 2
    assert reg._resolved_max_features() == 2

    with pytest.raises(ValueError):
        DirichletMultinomialBaggingRFClassifier(max_features=2, mtry=3)
