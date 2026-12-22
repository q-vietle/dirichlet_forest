import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.model_selection import GridSearchCV

from dirichlet_forest import DirichletWeightedRFClassifier, alpha_grid, alpha_upper_bound


@pytest.mark.parametrize("n", [50, 1000])
@pytest.mark.parametrize("eps", [0.01, 0.05])
def test_bound_keeps_weights_within_eps_of_equal(n, eps):
    alpha = alpha_upper_bound(n, eps)
    exact = (n - 1) / (n * (n * alpha + 1))
    assert np.sqrt(exact) == pytest.approx(eps)
    p = np.random.default_rng(0).dirichlet(np.full(n, alpha), size=2000)
    distance = np.linalg.norm(p - 1 / n, axis=1)
    assert np.mean(distance**2) == pytest.approx(exact, rel=0.05)
    assert distance.mean() <= eps


def test_grid_is_increasing_and_ends_at_the_bound():
    grid = alpha_grid(500, num=8)
    assert grid.shape == (8,)
    assert np.all(np.diff(grid) > 0)
    assert grid[0] == pytest.approx(1 / 500)
    assert grid[-1] == alpha_upper_bound(500)


def test_bad_input_is_rejected():
    with pytest.raises(ValueError):
        alpha_upper_bound(1)
    with pytest.raises(ValueError):
        alpha_upper_bound(100, eps=0)
    with pytest.raises(ValueError):
        alpha_grid(100, min_total=0)


def test_grid_works_in_grid_search():
    X, y = make_classification(n_samples=150, n_features=6, n_informative=4, random_state=0)
    search = GridSearchCV(
        DirichletWeightedRFClassifier(n_estimators=20, random_state=0),
        {"alpha": alpha_grid(100, num=4)},
        scoring="neg_log_loss",
        cv=3,
        error_score="raise",
    ).fit(X, y)
    assert search.best_params_["alpha"] in alpha_grid(100, num=4)
