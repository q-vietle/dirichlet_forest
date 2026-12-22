"""Checks on the scoring and the choice of settings behind the README results."""

import sys
from pathlib import Path

import numpy as np
import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("matplotlib")
pytest.importorskip("tqdm")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "results"))

from readme_figures import choose_on_other_splits, expected_choice  # noqa: E402
from run_dirichlet_forest_grid import probability_scores  # noqa: E402


def test_setting_is_chosen_without_the_scored_split():
    # Setting b looks best only because of split 0, so it must not be used for split 0.
    scores = pd.DataFrame({"a": [1.0, 1.0, 1.0], "b": [-9.0, 2.0, 2.0]})
    chosen = choose_on_other_splits(scores, higher_is_better=False)
    assert chosen.tolist() == [1.0, 2.0, 2.0]


def test_settings_with_a_failed_fit_are_dropped():
    scores = pd.DataFrame({"a": [0.5, 0.5, 0.5], "b": [0.9, np.nan, 0.9]})
    assert choose_on_other_splits(scores, higher_is_better=True).tolist() == [0.5, 0.5, 0.5]


def test_expected_choice_with_every_setting_matches_the_direct_choice():
    rng = np.random.default_rng(0)
    scores = pd.DataFrame(rng.random((10, 6)))
    direct = choose_on_other_splits(scores, higher_is_better=False).mean()
    assert expected_choice(scores, 6, rng, draws=3) == pytest.approx(direct)
    assert expected_choice(scores, 1, rng, draws=20_000) == pytest.approx(scores.to_numpy().mean(), abs=0.01)


def test_parameter_search_runs_on_a_small_dataset(tmp_path):
    from sklearn.datasets import load_iris

    import run_parameter_search as search
    from run_dirichlet_forest_grid import DatasetBundle

    X, y = load_iris(return_X_y=True)
    bundle = DatasetBundle(name="iris", X=X, y=y, classes=np.unique(y))
    alphas = search.alpha_grid(120, num=12, eps=0.01, min_total=1e-2)
    for setting in search.random_settings(3):
        for method in ("RF", "DW"):
            assert 0.5 < search.search_one(bundle, 0, method, setting)["accuracy"] <= 1
            model = search.build(method, setting, alphas, 120, 0)
            assert model.max_features == setting["max_features"]


@pytest.mark.filterwarnings("ignore:Only one class")
def test_probability_scores():
    proba = np.array([[1.0, 0.0], [0.25, 0.75]])
    good = probability_scores(np.array([0, 1]), proba, n_estimators=200)
    assert good["brier"] == pytest.approx(0.5 * (0.25**2 + 0.25**2))
    assert good["zero_prob_rows"] == 0
    bad = probability_scores(np.array([1, 1]), proba, n_estimators=200)
    assert bad["zero_prob_rows"] == 1
    # One row with probability zero costs log(2 * 201) after smoothing and about 36 without it.
    smooth_second = -np.log((200 * 0.75 + 0.5) / 201)
    assert bad["logloss_smooth"] == pytest.approx((np.log(402) + smooth_second) / 2)
    assert bad["logloss"] > 17
