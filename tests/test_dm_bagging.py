import numpy as np
import pytest
from sklearn.datasets import make_classification, make_regression

from dirichlet_forest import (
    DirichletMultinomialBaggingRFClassifier,
    DirichletMultinomialBaggingRFRegressor,
)


def new_rows(n_features):
    return np.random.default_rng(0).normal(size=(300, n_features))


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
    c3 = DirichletMultinomialBaggingRFClassifier(n_estimators=7, alpha=0.7, random_state=43)
    new = new_rows(6)
    p1, p2, p3 = (c.fit(X, y).predict_proba(new) for c in (c1, c2, c3))
    np.testing.assert_allclose(p1, p2, rtol=1e-8, atol=1e-8)
    assert not np.allclose(p1, p3)


@pytest.mark.parametrize("n_jobs", [2, -1])
def test_dm_parallel_matches_serial(n_jobs):
    X, y = make_classification(n_samples=150, n_features=6, n_informative=4, random_state=1)
    settings = dict(n_estimators=40, alpha=0.7, random_state=0, oob_score=True)
    serial = DirichletMultinomialBaggingRFClassifier(**settings).fit(X, y)
    parallel = DirichletMultinomialBaggingRFClassifier(**settings, n_jobs=n_jobs).fit(X, y)
    np.testing.assert_array_equal(serial.predict_proba(new_rows(6)), parallel.predict_proba(new_rows(6)))
    np.testing.assert_array_equal(serial.sample_counts_, parallel.sample_counts_)
    np.testing.assert_array_equal(serial.oob_decision_function_, parallel.oob_decision_function_)

    X, y = make_regression(n_samples=150, n_features=6, noise=1.0, random_state=1)
    serial = DirichletMultinomialBaggingRFRegressor(**settings).fit(X, y)
    parallel = DirichletMultinomialBaggingRFRegressor(**settings, n_jobs=n_jobs).fit(X, y)
    np.testing.assert_array_equal(serial.predict(new_rows(6)), parallel.predict(new_rows(6)))
    np.testing.assert_array_equal(serial.oob_prediction_, parallel.oob_prediction_)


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
    np.testing.assert_allclose(c1.predict_proba(new_rows(6)), c2.predict_proba(new_rows(6)), rtol=1e-8, atol=1e-8)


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
    r4 = DirichletMultinomialBaggingRFRegressor(n_estimators=15, alpha=1.0, random_state=1).fit(X, y)
    np.testing.assert_allclose(r1.predict(new_rows(8)), r2.predict(new_rows(8)), rtol=1e-8, atol=1e-8)
    assert not np.allclose(r1.predict(new_rows(8)), r4.predict(new_rows(8)))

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
