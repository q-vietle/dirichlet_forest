#!/usr/bin/env python
"""Run Dirichlet forest experiments across multiple datasets and seeds."""

from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from sklearn.datasets import fetch_openml, load_breast_cancer, load_digits, load_iris
from sklearn.ensemble import BaggingClassifier, ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier

from dirichlet_forest import (
    DirichletMultinomialBaggingRFClassifier,
    DirichletWeightedRFClassifier,
)


AVAILABLE_DATASETS = [
    "adult",
    "banknote",
    "breast_cancer",
    "credit_g",
    "digits",
    "ecoli",
    "glass",
    "ionosphere",
    "iris",
    "letter",
    "magic04",
    "optdigits",
    "page_blocks",
    "pendigits",
    "phoneme",
]

SKLEARN_LOADERS = {
    "breast_cancer": load_breast_cancer,
    "digits": load_digits,
    "iris": load_iris,
}

OPENML_DATASETS = {
    "adult": {"data_id": 1590},
    "banknote": {"data_id": 1462},
    "credit_g": {"data_id": 31},
    "ecoli": {"data_id": 39},
    "glass": {"data_id": 41},
    "ionosphere": {"data_id": 59},
    "letter": {"data_id": 6},
    "magic04": {"data_id": 1120},
    "optdigits": {"data_id": 28},
    "page_blocks": {"data_id": 30},
    "pendigits": {"data_id": 32},
    "phoneme": {"data_id": 1489},
}

DIRICHLET_METHODS = {
    "DM": DirichletMultinomialBaggingRFClassifier,
    "DW": DirichletWeightedRFClassifier,
}

BASELINE_BUILDERS = {
    "RF-bootstrap": lambda seed, n_estimators: RandomForestClassifier(
        n_estimators=n_estimators,
        bootstrap=True,
        criterion="gini",
        max_features="sqrt",
        n_jobs=-1,
        random_state=seed,
    ),
    "RF-no-bootstrap": lambda seed, n_estimators: RandomForestClassifier(
        n_estimators=n_estimators,
        bootstrap=False,
        criterion="gini",
        max_features="sqrt",
        n_jobs=-1,
        random_state=seed,
    ),
    "ET": lambda seed, n_estimators: ExtraTreesClassifier(
        n_estimators=n_estimators,
        bootstrap=False,
        criterion="gini",
        max_features="sqrt",
        n_jobs=-1,
        random_state=seed,
    ),
}

BASELINE_ORDER = ["RF-bootstrap", "RF-no-bootstrap", "ET", "Subsample"]
ALL_METHOD_ORDER = ["RF-bootstrap", "RF-no-bootstrap", "ET", "Subsample", "DM", "DW"]


@dataclass
class DatasetBundle:
    """Container for preprocessed dataset tensors and metadata."""

    name: str
    X: np.ndarray
    y: np.ndarray
    classes: np.ndarray

    @property
    def n_samples(self) -> int:
        return self.X.shape[0]

    @property
    def n_features(self) -> int:
        return self.X.shape[1]

    @property
    def n_classes(self) -> int:
        return len(self.classes)


def alpha_cap(n: int, eps: float = 0.01) -> float:
    """Compute the maximum admissible Dirichlet α for a given sample size."""

    if n <= 1:
        raise ValueError("n must be greater than 1 for alpha_cap computation")
    cap = (n - 1) / (n * n * eps * eps) - 1.0 / n
    return max(cap, np.finfo(float).eps)


def make_alpha_grid(n: int, eps: float, min_total_concentration: float) -> np.ndarray:
    """Generate a geometric grid of α values translated from T = n * α."""

    cap = alpha_cap(n, eps)
    if not np.isfinite(cap) or cap <= 0:
        return np.array([cap], dtype=float)

    min_total_concentration = max(float(min_total_concentration), np.nextafter(0.0, 1.0))
    T_min = max(1e-3, min_total_concentration)
    T_max = n * cap
    if T_max <= T_min:
        return np.array([min(T_max / n, cap)], dtype=float)

    ratio = T_max / T_min
    if ratio >= 1e3:
        num = 12
    elif ratio >= 50:
        num = 8
    else:
        num = 6

    T_values = np.geomspace(T_min, T_max, num=num)
    T_values = T_values[T_values >= min_total_concentration]
    if T_values.size == 0:
        T_values = np.array([min_total_concentration], dtype=float)
    T_values = np.clip(T_values, min_total_concentration, T_max)
    alphas = np.clip(T_values / n, np.nextafter(0.0, 1.0), cap)
    alphas = np.unique(np.append(alphas, cap))
    return np.sort(alphas)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command line arguments."""

    parser = argparse.ArgumentParser(description="Run Dirichlet forest grid search experiments.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["all"],
        help="Datasets to include (names) or 'all' for the full benchmark subset.",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        default=10,
        help="Number of random seeds to evaluate (uses range(seeds)).",
    )
    parser.add_argument(
        "--n_estimators",
        type=int,
        default=200,
        help="Number of estimators for all ensemble models.",
    )
    parser.add_argument(
        "--epsilon",
        type=float,
        default=0.01,
        help="Epsilon value controlling the Dirichlet alpha cap computation.",
    )
    parser.add_argument(
        "--min_total_concentration",
        type=float,
        default=1e-2,
        help=
        "Lower bound on the total Dirichlet concentration T = n * alpha to avoid numerical underflow.",
    )
    parser.add_argument(
        "--outdir",
        type=str,
        default="results",
        help="Output directory for CSV files and plots.",
    )
    return parser.parse_args(argv)


def resolve_datasets(selected: Iterable[str]) -> List[str]:
    """Validate requested datasets and expand shortcuts."""

    selected = [name.lower() for name in selected]
    if not selected or selected == ["all"]:
        return list(AVAILABLE_DATASETS)
    invalid = [name for name in selected if name not in AVAILABLE_DATASETS]
    if invalid:
        raise ValueError(f"Unknown dataset(s): {', '.join(invalid)}")
    return selected


def load_dataset(name: str) -> DatasetBundle:
    """Load, clean, and one-hot encode a dataset by name."""

    if name in SKLEARN_LOADERS:
        dataset = SKLEARN_LOADERS[name](as_frame=True)
        X_df = dataset.data.copy()
        y_series = dataset.target
    else:
        fetch_kwargs = OPENML_DATASETS.get(name)
        if fetch_kwargs is None:
            raise ValueError(f"No loader configured for dataset '{name}'")
        dataset = fetch_openml(as_frame=True, **fetch_kwargs)
        if isinstance(dataset.data, pd.DataFrame):
            X_df = dataset.data.copy()
        else:
            X_df = pd.DataFrame(dataset.data, columns=dataset.feature_names)
        target = dataset.target
        if isinstance(target, pd.DataFrame):
            y_series = target.iloc[:, 0]
        else:
            y_series = pd.Series(target, name=getattr(target, "name", "target"))

    if y_series.name is None:
        y_series = y_series.rename("target")

    combined = pd.concat([X_df, y_series], axis=1)
    combined = combined.dropna(axis=0)
    X_df_clean = combined.drop(columns=[y_series.name])
    y_clean = combined[y_series.name]

    X_encoded = pd.get_dummies(X_df_clean, drop_first=False, dtype=float)
    X = X_encoded.to_numpy(dtype=np.float64, copy=False)

    encoder = LabelEncoder()
    y = encoder.fit_transform(y_clean)

    return DatasetBundle(name=name, X=X, y=y, classes=encoder.classes_)


def evaluate_model(
    model,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    n_classes: int,
) -> Dict[str, float]:
    """Fit a classifier and compute accuracy, log-loss, and AUROC."""

    start = time.perf_counter()
    model.fit(X_train, y_train)
    fit_time = time.perf_counter() - start

    proba = None
    predict_time = math.nan

    if hasattr(model, "predict_proba"):
        start = time.perf_counter()
        proba = model.predict_proba(X_test)
        predict_time = time.perf_counter() - start
    else:
        start = time.perf_counter()
        _ = model.predict(X_test)
        predict_time = time.perf_counter() - start

    if proba is not None:
        model_classes = getattr(model, "classes_", None)
        if model_classes is not None and len(model_classes) != n_classes:
            aligned = np.zeros((proba.shape[0], n_classes), dtype=float)
            model_classes = np.asarray(model_classes, dtype=int)
            aligned[:, model_classes] = proba
            proba = aligned
    accuracy = math.nan
    logloss = math.nan
    auroc = math.nan

    if proba is not None:
        y_pred = np.argmax(proba, axis=1)
        accuracy = accuracy_score(y_test, y_pred)
        try:
            logloss = log_loss(y_test, proba, labels=np.arange(n_classes))
        except ValueError:
            logloss = math.nan
        try:
            if n_classes == 2:
                auroc = roc_auc_score(y_test, proba[:, 1])
            else:
                auroc = roc_auc_score(y_test, proba, multi_class="ovr")
        except ValueError:
            auroc = math.nan
    else:
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)

    return {
        "accuracy": float(accuracy),
        "logloss": float(logloss),
        "auroc": float(auroc),
        "fit_time_sec": float(fit_time),
        "predict_time_sec": float(predict_time),
    }


def make_nan_metrics() -> Dict[str, float]:
    """Return a metrics dictionary filled with NaNs."""

    return {
        "accuracy": math.nan,
        "logloss": math.nan,
        "auroc": math.nan,
        "fit_time_sec": math.nan,
        "predict_time_sec": math.nan,
    }


def mean_and_se(values: Sequence[float]) -> Tuple[float, float]:
    """Return mean and standard error ignoring NaNs."""

    arr = np.asarray(list(values), dtype=float)
    arr = arr[~np.isnan(arr)]
    if arr.size == 0:
        return math.nan, math.nan
    mean = float(arr.mean())
    if arr.size > 1:
        se = float(arr.std(ddof=1) / math.sqrt(arr.size))
    else:
        se = 0.0
    return mean, se


def ensure_directory(path: Path) -> None:
    """Create a directory path if it does not already exist."""

    path.mkdir(parents=True, exist_ok=True)


def format_metric(values: Sequence[float]) -> str:
    """Return mean ± standard error for a list of metric values."""

    mean, se = mean_and_se(values)
    if math.isnan(mean):
        return "nan"
    return f"{mean:.4f} ± {se:.4f}"


def build_subsample_model(seed: int, n_estimators: int, train_size: int) -> BaggingClassifier:
    """Create the requested subsampling bagging classifier."""

    max_samples = int(round(0.632 * float(train_size)))
    max_samples = max(1, min(train_size, max_samples))
    base_tree = DecisionTreeClassifier(max_features="sqrt", random_state=seed)
    return BaggingClassifier(
        estimator=base_tree,
        n_estimators=n_estimators,
        bootstrap=False,
        max_samples=max_samples,
        random_state=seed,
        n_jobs=-1,
    )


def aggregate_best_alpha(summary_df: pd.DataFrame) -> Dict[Tuple[str, str], float]:
    """Select the best alpha per dataset for DM and DW based on mean accuracy."""

    best_alpha: Dict[Tuple[str, str], float] = {}
    for (dataset, method), subset in summary_df.dropna(subset=["alpha"]).groupby(["dataset", "method"]):
        grouped = (
            subset
            .groupby("alpha", as_index=False)
            .agg(
                accuracy=("accuracy", "mean"),
                logloss=("logloss", "mean"),
                auroc=("auroc", "mean"),
            )
        )
        grouped = grouped.dropna(subset=["accuracy"])
        if grouped.empty:
            continue
        grouped = grouped.sort_values(
            by=["accuracy", "logloss", "auroc"],
            ascending=[False, True, False],
        )
        alpha_star = float(grouped.iloc[0]["alpha"])
        best_alpha[(dataset, method)] = alpha_star
    return best_alpha


def write_best_alpha_csv(
    summary_df: pd.DataFrame,
    alpha_map: Dict[Tuple[str, str], float],
    output_path: Path,
) -> None:
    """Write per-dataset best alpha selections and their average metrics."""

    records: List[Dict[str, float]] = []
    for (dataset, method), alpha_value in alpha_map.items():
        subset = summary_df[
            (summary_df["dataset"] == dataset)
            & (summary_df["method"] == method)
            & np.isclose(summary_df["alpha"], alpha_value)
        ]
        if subset.empty:
            continue
        records.append(
            {
                "dataset": dataset,
                "method": method,
                "alpha": alpha_value,
                "accuracy": float(subset["accuracy"].mean()),
                "logloss": float(subset["logloss"].mean()),
                "auroc": float(subset["auroc"].mean()),
            }
        )
    best_df = pd.DataFrame(records)
    best_df = best_df.sort_values(["dataset", "method"])
    best_df.to_csv(output_path, index=False)


def print_summary_table(
    summary_df: pd.DataFrame,
    alpha_map: Dict[Tuple[str, str], float],
    datasets: Sequence[str],
) -> None:
    """Print a mean ± s.e. table per dataset and method."""

    for dataset in datasets:
        subset = summary_df[summary_df["dataset"] == dataset]
        if subset.empty:
            continue
        rows = []
        for method in ALL_METHOD_ORDER:
            if method in DIRICHLET_METHODS:
                alpha_value = alpha_map.get((dataset, method))
                if alpha_value is None:
                    continue
                method_df = subset[
                    (subset["method"] == method)
                    & np.isclose(subset["alpha"], alpha_value)
                ]
            elif method == "Subsample":
                method_df = subset[subset["method"] == method]
            else:
                method_df = subset[subset["method"] == method]
            if method_df.empty:
                continue
            rows.append(
                {
                    "method": method,
                    "accuracy": format_metric(method_df["accuracy"].values),
                    "logloss": format_metric(method_df["logloss"].values),
                    "auroc": format_metric(method_df["auroc"].values),
                }
            )
        if not rows:
            continue
        table_df = pd.DataFrame(rows)
        print(f"\nDataset: {dataset}")
        print(table_df.to_string(index=False))


def plot_alpha_curves(
    summary_df: pd.DataFrame,
    alpha_map: Dict[Tuple[str, str], float],
    train_sizes: Dict[str, int],
    plots_dir: Path,
    datasets: Sequence[str],
    default_test_size: float = 0.2,
) -> None:
    """Generate per-dataset alpha grid line plots for DM and DW."""

    import matplotlib.pyplot as plt

    ensure_directory(plots_dir)

    cmap = plt.get_cmap("tab10")
    method_colors = {
        method: cmap(i % cmap.N)
        for i, method in enumerate(ALL_METHOD_ORDER)
    }

    for dataset in datasets:
        dataset_df = summary_df[
            (summary_df["dataset"] == dataset)
            & summary_df["method"].isin(DIRICHLET_METHODS.keys())
        ]
        if dataset_df.empty:
            continue
        train_size = train_sizes.get(dataset)
        if train_size is None:
            dataset_rows = summary_df[summary_df["dataset"] == dataset]
            if dataset_rows.empty:
                continue
            total_n = float(dataset_rows["n"].iloc[0])
            train_size = int(round(total_n * (1.0 - default_test_size)))
            train_sizes[dataset] = train_size
        fig, axes = plt.subplots(3, 1, figsize=(8, 10), sharex=True)
        metrics = ["accuracy", "logloss", "auroc"]
        agg_spec = {metric: ["mean", "std", "count"] for metric in metrics}
        for method, group in dataset_df.groupby("method"):
            grouped = group.groupby("alpha").agg(agg_spec)
            grouped.columns = ["_".join(col).strip("_") for col in grouped.columns]
            for metric in metrics:
                count = grouped.get(f"{metric}_count", pd.Series(dtype=float))
                std = grouped.get(f"{metric}_std", pd.Series(dtype=float))
                if count.empty:
                    grouped[f"{metric}_se"] = np.nan
                    continue
                count = count.astype(float)
                with np.errstate(divide="ignore", invalid="ignore"):
                    se = std / np.sqrt(np.maximum(count, 1.0))
                se[count <= 1] = 0.0
                grouped[f"{metric}_se"] = se
            grouped = grouped.sort_index()
            subset_cols = [f"{metric}_mean" for metric in metrics]
            grouped = grouped.dropna(subset=subset_cols, how="all")
            if grouped.empty:
                continue
            T_values = grouped.index.to_numpy(dtype=float) * float(train_size)
            log_T = np.log10(T_values)
            for idx, metric in enumerate(metrics):
                mean_vals = grouped.get(f"{metric}_mean")
                se_vals = grouped.get(f"{metric}_se")
                if mean_vals is None:
                    continue
                label = method if idx == 0 else None
                axes[idx].errorbar(
                    log_T,
                    mean_vals.to_numpy(dtype=float),
                    yerr=None if se_vals is None else se_vals.to_numpy(dtype=float),
                    marker="o",
                    color=method_colors.get(method),
                    label=label,
                    capsize=3,
                )
                axes[idx].set_ylabel(metric.capitalize())

        baseline_methods = [m for m in ALL_METHOD_ORDER if m not in DIRICHLET_METHODS]
        for idx, metric in enumerate(metrics):
            ax = axes[idx]
            xmin, xmax = ax.get_xlim()
            for method in baseline_methods:
                method_df = summary_df[
                    (summary_df["dataset"] == dataset)
                    & (summary_df["method"] == method)
                ]
                if method_df.empty:
                    continue
                mean_val, se_val = mean_and_se(method_df[metric].values)
                if math.isnan(mean_val):
                    continue
                label = method if idx == 0 else None
                color = method_colors.get(method)
                ax.axhline(mean_val, linestyle="--", color=color, label=label)
                if not math.isnan(se_val) and se_val > 0:
                    lower = mean_val - se_val
                    upper = mean_val + se_val
                    ax.axhspan(lower, upper, color=color, alpha=0.08, zorder=0)
            ax.set_xlim(xmin, xmax)
        axes[-1].set_xlabel("log10(T)")
        axes[0].legend(loc="best")
        fig.suptitle(f"{dataset}: Dirichlet grid metrics")
        fig.tight_layout(rect=[0, 0.03, 1, 0.97])
        fig.savefig(plots_dir / f"{dataset}_grid.png", dpi=200)
        plt.close(fig)
def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    datasets = resolve_datasets(args.datasets)
    seeds = list(range(args.seeds))

    outdir = Path(args.outdir)
    ensure_directory(outdir)
    plots_dir = outdir / "plots"

    summary_rows: List[Dict[str, float]] = []
    train_sizes: Dict[str, int] = {}

    dataset_bar = tqdm(datasets, desc="Datasets")
    for dataset_name in dataset_bar:
        bundle = load_dataset(dataset_name)
        dataset_bar.set_postfix({"n": bundle.n_samples, "d": bundle.n_features})
        dataset_summary_rows_before = len(summary_rows)

        split_generator = StratifiedShuffleSplit(
            n_splits=1,
            test_size=0.2,
            random_state=0,
        )
        default_train_size = None
        # Determine consistent train size by running a dummy split with a fixed seed.
        for train_idx, _ in split_generator.split(bundle.X, bundle.y):
            default_train_size = len(train_idx)
        if default_train_size is None:
            raise RuntimeError("Failed to compute train size for dataset splits")

        train_sizes[dataset_name] = default_train_size
        alpha_grid = make_alpha_grid(
            default_train_size,
            args.epsilon,
            args.min_total_concentration,
        )

        seed_bar = tqdm(seeds, desc=f"{dataset_name} seeds", leave=False)
        for seed in seed_bar:
            splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
            for train_idx, test_idx in splitter.split(bundle.X, bundle.y):
                X_train, X_test = bundle.X[train_idx], bundle.X[test_idx]
                y_train, y_test = bundle.y[train_idx], bundle.y[test_idx]

            train_size = len(train_idx)
            if train_size != default_train_size:
                seed_bar.write(
                    f"Warning: train size mismatch for {dataset_name} seed {seed}; recomputing alpha grid."
                )
                train_sizes[dataset_name] = train_size
                alpha_grid = make_alpha_grid(
                    train_size,
                    args.epsilon,
                    args.min_total_concentration,
                )

            # Dirichlet methods grid search
            for method_label, estimator_cls in DIRICHLET_METHODS.items():
                for alpha in alpha_grid:
                    estimator = estimator_cls(
                        n_estimators=args.n_estimators,
                        alpha=float(alpha),
                        max_features="sqrt",
                        random_state=seed,
                        n_jobs=-1,
                    )
                    try:
                        metrics = evaluate_model(
                            estimator,
                            X_train,
                            y_train,
                            X_test,
                            y_test,
                            bundle.n_classes,
                        )
                    except Exception as exc:  # noqa: BLE001
                        seed_bar.write(
                            f"Dirichlet fit failed ({dataset_name}, {method_label}, seed={seed}, alpha={alpha:.3g}): {exc}"
                        )
                        metrics = make_nan_metrics()
                    summary_rows.append(
                        {
                            "dataset": dataset_name,
                            "method": method_label,
                            "seed": seed,
                            "n": bundle.n_samples,
                            "d": bundle.n_features,
                            "C": bundle.n_classes,
                            "alpha": float(alpha),
                            "accuracy": metrics["accuracy"],
                            "logloss": metrics["logloss"],
                            "auroc": metrics["auroc"],
                            "fit_time_sec": metrics["fit_time_sec"],
                            "predict_time_sec": metrics["predict_time_sec"],
                        }
                    )

            # Baseline methods
            subsample_model = build_subsample_model(seed, args.n_estimators, train_size)
            baseline_models = {
                **{name: builder(seed, args.n_estimators) for name, builder in BASELINE_BUILDERS.items()},
                "Subsample": subsample_model,
            }
            for method_label, estimator in baseline_models.items():
                try:
                    metrics = evaluate_model(
                        estimator,
                        X_train,
                        y_train,
                        X_test,
                        y_test,
                        bundle.n_classes,
                    )
                except Exception as exc:  # noqa: BLE001
                    seed_bar.write(
                        f"Baseline fit failed ({dataset_name}, {method_label}, seed={seed}): {exc}"
                    )
                    metrics = make_nan_metrics()
                summary_rows.append(
                    {
                        "dataset": dataset_name,
                        "method": method_label,
                        "seed": seed,
                        "n": bundle.n_samples,
                        "d": bundle.n_features,
                        "C": bundle.n_classes,
                        "alpha": math.nan,
                        "accuracy": metrics["accuracy"],
                        "logloss": metrics["logloss"],
                        "auroc": metrics["auroc"],
                        "fit_time_sec": metrics["fit_time_sec"],
                        "predict_time_sec": metrics["predict_time_sec"],
                    }
                )

        dataset_bar.write(
            f"Processed {dataset_name}: {len(summary_rows) - dataset_summary_rows_before} rows appended."
        )

    summary_df = pd.DataFrame(summary_rows)
    summary_path = outdir / "summary.csv"
    summary_df.to_csv(summary_path, index=False)

    alpha_map = aggregate_best_alpha(summary_df)
    write_best_alpha_csv(summary_df, alpha_map, outdir / "best_alpha.csv")

    plot_alpha_curves(summary_df, alpha_map, train_sizes, plots_dir, datasets)

    print_summary_table(summary_df, alpha_map, datasets)

    print(f"\nSummary written to {summary_path}")
    print(f"Best alpha selections written to {outdir / 'best_alpha.csv'}")
    print(f"Plots saved under {plots_dir}/")

    return 0


if __name__ == "__main__":
    sys.exit(main())
