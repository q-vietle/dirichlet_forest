#!/usr/bin/env python
"""Is tuning alpha alone enough? Searches over several tree parameters, for the same splits as summary.csv.

``run_dirichlet_forest_grid.py`` gives every method 12 candidates: 12 values of alpha for the Dirichlet
forests and 12 bootstrap settings for the random forest. This script adds 24 random settings of
max_features, min_samples_leaf and max_depth to each, combined with a bootstrap setting (random forest) or a
value of alpha (DW). It also records how the scores change with the number of trees.

    python run_parameter_search.py --workers 4

Writes ``results/parameter_search.csv`` and ``results/tree_counts.csv``.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

from dirichlet_forest import DirichletWeightedRFClassifier, alpha_grid
from run_dirichlet_forest_grid import (
    AVAILABLE_DATASETS,
    evaluate_model,
    load_dataset,
    make_nan_metrics,
    probability_scores,
    split_indices,
)

N_TREES = 200
TREE_COUNTS = (10, 25, 50, 100, 200, 400, 800)


def random_settings(num: int = 24, seed: int = 0) -> list[dict]:
    """The same ``num`` settings for every dataset and split."""

    rng = np.random.default_rng(seed)
    pick = lambda options: options[rng.integers(len(options))]  # noqa: E731
    return [
        {
            "setting": i,
            "max_features": pick(["sqrt", "log2", 0.3, 0.5, 0.8, 1.0]),
            "min_samples_leaf": pick([1, 2, 4, 8, 16]),
            "max_depth": pick([None, None, 8, 16, 24]),
            "max_samples": pick(["none", 1.0, 0.3, 0.5, 0.7, 0.9]),  # "none": no bootstrap
            "alpha_step": int(rng.integers(3, 12)),  # position on the grid of 12 values of alpha
        }
        for i in range(num)
    ]


def build(method: str, setting: dict, alphas: np.ndarray, n_train: int, seed: int):
    shared = {
        "n_estimators": N_TREES,
        "max_features": setting["max_features"],
        "max_depth": setting["max_depth"],
        "random_state": seed,
        "n_jobs": 1,
    }
    leaf = setting["min_samples_leaf"]
    if method == "DW":
        tree = DecisionTreeClassifier(min_samples_leaf=leaf)
        return DirichletWeightedRFClassifier(alpha=float(alphas[setting["alpha_step"]]), base_estimator=tree, **shared)
    share = setting["max_samples"]
    if share == "none":
        return RandomForestClassifier(min_samples_leaf=leaf, bootstrap=False, **shared)
    rows = None if share == 1.0 else int(round(share * n_train))
    return RandomForestClassifier(min_samples_leaf=leaf, max_samples=rows, **shared)


def search_one(bundle, seed: int, method: str, setting: dict) -> dict:
    train, test = split_indices(bundle, seed)
    alphas = alpha_grid(len(train), num=12, eps=0.01, min_total=1e-2)
    try:
        scores = evaluate_model(
            build(method, setting, alphas, len(train), seed),
            bundle.X[train], bundle.y[train], bundle.X[test], bundle.y[test], bundle.n_classes, N_TREES,
        )
    except ValueError:
        scores = make_nan_metrics()
    row = {"dataset": bundle.name, "method": method, "seed": seed, **setting}
    row["alpha"] = float(alphas[setting["alpha_step"]]) if method == "DW" else math.nan
    return {**row, **scores}


def tree_counts_one(bundle, seed: int, method: str, alpha: float) -> list[dict]:
    """Scores of the first 10, 25, ... trees of one forest of 800."""

    train, test = split_indices(bundle, seed)
    shared = {"n_estimators": max(TREE_COUNTS), "max_features": "sqrt", "random_state": seed, "n_jobs": 1}
    if method == "DW":
        model = DirichletWeightedRFClassifier(alpha=alpha, **shared)
    else:
        model = RandomForestClassifier(**shared)
    model.fit(bundle.X[train], bundle.y[train])
    X_test, y_test = bundle.X[test].astype(np.float32), bundle.y[test]
    columns = np.asarray(model.classes_, dtype=int)
    total, rows = np.zeros((len(test), bundle.n_classes)), []
    for i, tree in enumerate(model.estimators_, start=1):
        total[:, columns] += tree.predict_proba(X_test)
        if i in TREE_COUNTS:
            scores = probability_scores(y_test, total / i, i)
            rows.append({"dataset": bundle.name, "method": method, "seed": seed, "alpha": alpha, "trees": i, **scores})
    return rows


def main(argv=None, loader=load_dataset) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--datasets", nargs="+", default=AVAILABLE_DATASETS)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--settings", type=int, default=24)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--outdir", default="results")
    parser.add_argument("--summary", default="results/summary.csv", help="for the best alpha of each dataset")
    args = parser.parse_args(argv)
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    dw = pd.read_csv(args.summary).query("method == 'DW'")
    settings = random_settings(args.settings)
    searched, counted = [], []
    for name in args.datasets:
        bundle = loader(name)
        run = Parallel(n_jobs=args.workers)
        searched += run(
            delayed(search_one)(bundle, seed, method, setting)
            for seed in range(args.seeds) for method in ("RF", "DW") for setting in settings
        )
        best = dw[dw.dataset == name].groupby("alpha").logloss_smooth.mean().idxmin()
        few = Parallel(n_jobs=max(1, args.workers // 2))  # 800 trees take over 1 GB on letter
        for rows in few(
            delayed(tree_counts_one)(bundle, seed, method, float(best) if method == "DW" else math.nan)
            for seed in range(min(5, args.seeds)) for method in ("RF", "DW")
        ):
            counted += rows
        pd.DataFrame(searched).to_csv(out / "parameter_search.csv", index=False)
        pd.DataFrame(counted).to_csv(out / "tree_counts.csv", index=False)
        print(name, "done", flush=True)


if __name__ == "__main__":
    main()
