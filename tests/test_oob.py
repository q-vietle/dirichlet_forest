"""Out-of-bag output must follow the row order of the X passed to fit."""

import numpy as np
import pytest
from sklearn.datasets import make_classification, make_regression
from sklearn.metrics import r2_score

from dirichlet_forest import (
    DirichletMultinomialBaggingRFClassifier,
    DirichletMultinomialBaggingRFRegressor,
    oob_mask_from_counts,
)


def test_classifier_oob_rows_match_input_rows():
    X, y = make_classification(n_samples=300, n_features=8, n_informative=5, random_state=0)
    clf = DirichletMultinomialBaggingRFClassifier(n_estimators=150, oob_score=True, random_state=0).fit(X, y)
    from_rows = np.mean(clf.classes_[clf.oob_decision_function_.argmax(axis=1)] == y)
    assert from_rows == pytest.approx(clf.oob_score_)
    assert from_rows > 0.8


def test_regressor_oob_rows_match_input_rows():
    X, y = make_regression(n_samples=300, n_features=6, noise=1.0, random_state=0)
    reg = DirichletMultinomialBaggingRFRegressor(n_estimators=150, oob_score=True, random_state=0).fit(X, y)
    assert r2_score(y, reg.oob_prediction_) == pytest.approx(reg.oob_score_)
    assert np.corrcoef(y, reg.oob_prediction_)[0, 1] > 0.9


def test_oob_prediction_uses_only_trees_without_the_row():
    X, y = make_regression(n_samples=80, n_features=5, noise=1.0, random_state=1)
    reg = DirichletMultinomialBaggingRFRegressor(n_estimators=60, oob_score=True, random_state=0).fit(X, y)
    left_out = oob_mask_from_counts(reg.sample_counts_, len(X))
    per_tree = np.array([tree.predict(X) for tree in reg.estimators_])
    expected = np.array([per_tree[left_out[:, i], i].mean() for i in range(len(X))])
    np.testing.assert_allclose(reg.oob_prediction_, expected)


def test_integer_weights_count_copies_on_the_original_row():
    X, y = make_regression(n_samples=60, n_features=5, noise=1.0, random_state=2)
    weight = np.tile([0, 1, 3], 20)
    reg = DirichletMultinomialBaggingRFRegressor(n_estimators=80, oob_score=True, random_state=0)
    reg.fit(X, y, sample_weight=weight)
    counts = np.array(reg.sample_counts_)
    assert counts.shape == (80, 60)
    assert np.all(counts.sum(axis=1) == weight.sum())
    assert np.all(counts[:, weight == 0] == 0)
    assert np.isnan(reg.oob_prediction_[weight == 0]).all()
    # A row is out of bag only when none of its copies was drawn.
    per_tree = np.array([tree.predict(X) for tree in reg.estimators_])
    for i in np.flatnonzero(weight == 3):
        out = counts[:, i] == 0
        if out.any():
            assert reg.oob_prediction_[i] == pytest.approx(per_tree[out, i].mean())
