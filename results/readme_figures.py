"""Compute every README number and draw every README figure from the tables in results/.

A method with a setting to tune gets one score per split: the setting is the one that did best on the
other nine splits, separately for each metric. The same rule tunes alpha for DW and DM and the bootstrap
(on, off, or max_samples from 0.05 to 0.9) for the random forest, with 12 candidates each. The wide searches
add the 24 random settings of max_features, min_samples_leaf and max_depth in parameter_search.csv to these 12.

    python results/readme_figures.py

Writes comparison.csv (mean score per dataset), readme_numbers.csv and the figures in results/figures.
"""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats

from dirichlet_forest import alpha_upper_bound

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
FIGURES = HERE / "figures"
BLUE, ORANGE, PALE, GREY, INK = "#257de0", "#f47230", "#b9cfe8", "#9a9a9a", "#1a1a1a"

# Losses are compared as ratios, scores where higher is better as differences in percentage points.
LOSSES = ["logloss", "logloss_smooth", "brier"]
SCORES = ["auroc", "accuracy"]
METHODS = {
    "RF default": ["RF-bootstrap"],
    "RF tuned": ["RF-bootstrap", "RF-no-bootstrap", "RF-max-samples"],
    "RF no bootstrap": ["RF-no-bootstrap"],
    "Extra Trees": ["ET"],
    "Subsample": ["Subsample"],
    "DW": ["DW"],
    "DM": ["DM"],
    "RF wide search": ["RF-bootstrap", "RF-no-bootstrap", "RF-max-samples", "RF-wide"],
    "DW wide search": ["DW", "DW-wide"],
}
CHARACTERS = ["digits", "optdigits", "pendigits", "letter"]  # datasets about recognizing letters and digits
BUDGETS = (1, 2, 3, 4, 6, 8, 12, 16, 24)

plt.rcParams.update({
    "font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c4c4c4",
    "axes.labelcolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666",
    "legend.frameon": False, "savefig.dpi": 180, "figure.constrained_layout.use": True,
})


def choose_on_other_splits(scores, higher_is_better):
    """Score of each split at the setting with the best mean on the remaining splits.

    ``scores`` has one row per split and one column per setting. A setting that failed on any split is dropped.
    """

    scores = scores.dropna(axis=1)
    sign = 1 if higher_is_better else -1
    chosen = [scores.loc[k, (sign * scores.drop(index=k).mean()).idxmax()] for k in scores.index]
    return pd.Series(chosen, index=scores.index)


def load():
    table = pd.read_csv(HERE / "summary.csv")
    rank = table.groupby(["dataset", "method", "seed"]).alpha.rank()
    table["setting"] = table.method + "/" + rank.fillna(0).astype(int).astype(str) + "/" + table.max_samples.fillna(0).astype(str)
    wide = pd.read_csv(HERE / "parameter_search.csv")
    wide["method"] += "-wide"
    wide["setting"] = wide.method + "/" + wide.setting.astype(str)
    wide["n"] = wide.dataset.map(table.groupby("dataset").n.first())
    return pd.concat([table, wide], ignore_index=True)


def wide_form(data, methods, metric):
    return data[data.method.isin(methods)].pivot_table(index="seed", columns="setting", values=metric, dropna=False)


def expected_choice(scores, budget, rng, draws=1000):
    """Mean score when only ``budget`` random settings are tried and one is chosen on the other splits."""

    values = scores.to_numpy()
    others = values.sum(axis=0) - values
    tried = np.array([rng.choice(values.shape[1], budget, replace=False) for _ in range(draws)])
    best = others[:, tried].argmin(axis=2)[..., None]
    return np.take_along_axis(values[:, tried], best, axis=2).mean()


def search_budget(table, metric="logloss_smooth"):
    """Change against a default random forest when only some settings are tried.

    For DW the settings are the values of alpha that ``alpha_grid`` returns by default; for the random forest
    they are the 24 random settings. Each budget averages over random subsets of the settings.
    """

    rng = np.random.default_rng(0)
    rows = []
    for method, members in (("DW", ["DW"]), ("RF", ["RF-wide"])):
        pools = {}
        for dataset, data in table.groupby("dataset"):
            keep = data[(data.method != "DW") | (data.alpha * (0.8 * data.n).astype(int) >= 0.99)]
            pools[dataset] = wide_form(keep, members, metric).dropna(axis=1), data[data.method == "RF-bootstrap"][metric].mean()
        for budget in BUDGETS:
            if budget > min(scores.shape[1] for scores, _ in pools.values()):
                continue
            effect = [np.log(expected_choice(scores, budget, rng) / default) for scores, default in pools.values()]
            rows.append({"method": method, "settings_tried": budget, "percent_change": 100 * (np.exp(np.mean(effect)) - 1)})
    return pd.DataFrame(rows)


def tree_counts(metric="brier"):
    """Mean change of the score of the first k trees against all 800 trees of the same forest."""

    counts = pd.read_csv(HERE / "tree_counts.csv").groupby(["method", "dataset", "trees"])[metric].mean().unstack()
    change = np.log(counts.div(counts[800], axis=0)).groupby("method").mean()
    return 100 * (np.exp(change) - 1)


def compare(table):
    """Mean score of every method on every dataset, for every metric."""

    rows = []
    for (dataset, n), data in table.groupby(["dataset", "n"]):
        for metric in LOSSES + SCORES:
            row = {"dataset": dataset, "n": n, "metric": metric}
            for name, members in METHODS.items():
                scores = wide_form(data, members, metric)
                complete = scores.notna().all().any()
                row[name] = choose_on_other_splits(scores, metric in SCORES).mean() if complete else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def summarize(comparison, method, baseline, metric):
    """Mean effect over datasets with a 95% t interval, the number of datasets improved, and a Wilcoxon test."""

    data = comparison[comparison.metric == metric].dropna(subset=[method, baseline])
    if metric in LOSSES:
        effect = np.log(data[method] / data[baseline])
        better = effect < -1e-12
    else:
        effect = 100 * (data[method] - data[baseline])
        better = effect > 1e-9
    low, high = stats.t.interval(0.95, len(effect) - 1, effect.mean(), effect.sem())
    values = np.array([effect.mean(), low, high])
    if metric in LOSSES:
        values = 100 * (np.exp(values) - 1)
    p = stats.wilcoxon(effect[effect.abs() > 1e-12]).pvalue
    unit = "percent change" if metric in LOSSES else "percentage points"
    return dict(method=method, baseline=baseline, metric=metric, unit=unit, effect=values[0], low=values[1],
                high=values[2], datasets_better=int(better.sum()), datasets=len(effect), wilcoxon_p=p)


def numbers(table, comparison, budget, trees):
    pairs = [("DW", b) for b in ["RF default", "RF tuned", "RF no bootstrap", "Extra Trees", "DM"]]
    pairs += [("DM", b) for b in ["RF default", "RF tuned"]] + [("RF tuned", "RF default")]
    pairs += [("RF wide search", "RF default"), ("DW", "RF wide search"), ("DW wide search", "DW")]
    effects = pd.DataFrame([summarize(comparison, m, b, k) for m, b in pairs for k in LOSSES + SCORES])
    inside = comparison.dataset.isin(CHARACTERS)
    groups = [("character datasets", comparison[inside]), ("other datasets", comparison[~inside])]
    for group, data in groups:
        part = pd.DataFrame([summarize(data, m, b, "logloss_smooth") for m, b in [("DW wide search", "DW"), ("DW", "RF wide search")]])
        effects = pd.concat([effects, part.assign(metric=f"logloss_smooth, {group}")])
    facts = []
    dirichlet = table[table.method.isin(["DW", "DM"])]
    failed = dirichlet[dirichlet.accuracy.isna()]
    train_rows = (dirichlet.n * 0.8).astype(int)
    facts.append(("Dirichlet fits", len(dirichlet)))
    facts.append(("Dirichlet fits that failed", len(failed)))
    facts.append(("largest n * alpha of a failed fit", (failed.alpha * train_rows[failed.index]).max()))
    facts.append(("other fits that failed", int(table[~table.method.isin(["DW", "DM"])].accuracy.isna().sum())))
    facts += [(f"smoothed log-loss after {r.settings_tried} settings, {r.method}, percent change against RF default", r.percent_change)
              for r in budget.itertuples()]
    facts += [(f"Brier score of {k} trees, {m}, percent change against 800 trees", trees.loc[m, k])
              for m in trees.index for k in trees.columns]
    losses = comparison[comparison.metric == "logloss_smooth"].set_index("dataset")
    for dataset in CHARACTERS:
        for method in ["DW", "RF wide search", "DW wide search"]:
            change = 100 * (losses.loc[dataset, method] / losses.loc[dataset, "RF default"] - 1)
            facts.append((f"{dataset}: smoothed log-loss of {method}, percent change against RF default", change))
    single = table[table.method.isin(["RF-bootstrap", "RF-no-bootstrap", "ET", "Subsample"])]
    facts.append(("cost of one row with probability zero", -np.log(np.finfo(float).eps)))
    facts.append(("RF default: test rows with probability zero for the true class",
                  int(single[single.method == "RF-bootstrap"].zero_prob_rows.sum())))
    for name in ["DW", "RF-no-bootstrap"]:
        times = table[table.method.isin([name, "RF-bootstrap"])].groupby(["dataset", "method"]).fit_time_sec.mean().unstack()
        facts.append((f"fit time, {name} / RF default, geometric mean", float(np.exp(np.log(times[name] / times["RF-bootstrap"]).mean()))))
    smooth = dirichlet[dirichlet.method == "DW"].groupby(["dataset", "alpha"]).logloss_smooth.mean().reset_index()
    best = smooth.loc[smooth.groupby("dataset").logloss_smooth.idxmin()].set_index("dataset").alpha
    top = smooth.groupby("dataset").alpha.max()
    facts.append(("datasets where the largest alpha is best for DW (smoothed log-loss)", int(np.isclose(best, top).sum())))
    for dataset in ["pendigits", "phoneme", "adult"]:
        facts.append((f"best alpha for DW on {dataset} (smoothed log-loss)", best[dataset]))
        facts.append((f"upper bound for alpha on {dataset}", alpha_upper_bound(int(table[table.dataset == dataset].n.iloc[0] * 0.8))))
    facts = pd.DataFrame(facts, columns=["metric", "effect"]).assign(method="", unit="value")
    return pd.concat([effects, facts], ignore_index=True)


def draw_weights():
    n = 40
    rng = np.random.default_rng(4)
    panels = [("Bootstrap", rng.multinomial(n, np.full(n, 1 / n)), GREY)]
    panels += [(f"alpha = {a:g}", n * rng.dirichlet(np.full(n, a)), BLUE) for a in (0.1, 1, 20)]
    fig, axes = plt.subplots(1, 4, figsize=(8.6, 2.5), sharey=True)
    for ax, (title, weights, color) in zip(axes, panels):
        ax.bar(range(n), weights, color=color, width=0.75)
        ax.set_title(title, fontweight="normal")
        ax.set_xticks([])
    axes[0].set_ylabel("Weight in one tree")
    fig.supxlabel("40 training rows", color="#666666", fontsize=11)
    fig.savefig(FIGURES / "weights.png")
    plt.close(fig)


def draw_alpha(table):
    fig, axes = plt.subplots(1, 3, figsize=(8.8, 3.3), sharey=True)
    for ax, dataset in zip(axes, ["pendigits", "phoneme", "adult"]):
        data = table[table.dataset == dataset]
        mean = data.groupby("method").logloss_smooth.mean()
        reference = mean["RF-bootstrap"]
        curve = 100 * (data[data.method == "DW"].groupby("alpha").logloss_smooth.mean() / reference - 1)
        ax.axhline(0, color=INK, lw=1.2)
        ax.axhline(100 * (mean["RF-no-bootstrap"] / reference - 1), color=ORANGE, ls="--", lw=1.8)
        ax.plot(curve.index, curve, "o-", color=BLUE, lw=2, ms=5)
        ax.set(xscale="log", ylim=(-25, 60), xlim=(curve[curve < 75].index.min(), curve.index.max() * 1.5), xlabel="alpha")
        ax.set_title(dataset)
    axes[0].set_ylabel("Change in smoothed log-loss (%)")
    axes[0].text(0.98, 2, "random forest", transform=axes[0].get_yaxis_transform(), color=INK, fontsize=9.5, ha="right")
    axes[0].text(0.03, -23.5, "no bootstrap", transform=axes[0].get_yaxis_transform(), color=ORANGE, fontsize=9.5)
    fig.savefig(FIGURES / "alpha.png")
    plt.close(fig)


def draw_tuning(budget, trees):
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.2, 3.9))
    for ax in (left, right):
        ax.axhline(0, color=INK, lw=1.2)
    for method, color, marker in (("RF", ORANGE, "s-"), ("DW", BLUE, "o-")):
        curve = budget[budget.method == method]
        left.plot(curve.settings_tried, curve.percent_change, marker, color=color, lw=2, ms=5)
        right.plot(trees.columns, trees.loc[method], marker, color=color, lw=2, ms=5)
    left.text(9, 3, "random forest, random search\nover four parameters", color=ORANGE, fontsize=10)
    left.text(3.2, -14, "Dirichlet weights, alpha only", color=BLUE, fontsize=10)
    left.set(ylim=(-17, 34), xlim=(0, 25.5), xlabel="Settings tried", ylabel="Change in smoothed log-loss (%)")
    left.set_title("How many settings to try")
    right.set(xscale="log", xlabel="Number of trees", ylabel="Brier score above that of 800 trees (%)")
    right.set_xticks([10, 25, 50, 100, 200, 400, 800], ["10", "25", "50", "100", "200", "400", "800"])
    right.minorticks_off()
    right.set_title("How many trees to grow")
    fig.savefig(FIGURES / "tuning.png")
    plt.close(fig)


def draw_comparison(comparison):
    data = comparison[comparison.metric == "logloss_smooth"].set_index("dataset")
    change = 100 * (data[["DW", "RF tuned"]].div(data["RF default"], axis=0) - 1)
    change = change.sort_values("DW", ascending=False)
    y = np.arange(len(change))
    fig, ax = plt.subplots(figsize=(8.2, 5))
    ax.axvline(0, color=INK, lw=1.2)
    ax.hlines(y, change.min(axis=1), change.max(axis=1), color="#dddddd", lw=3, zorder=1)
    ax.scatter(change["RF tuned"], y, s=62, color=ORANGE, label="Random forest, bootstrap tuned", zorder=2)
    ax.scatter(change["DW"], y, s=62, color=BLUE, label="Dirichlet weights, alpha tuned", zorder=3)
    ax.set_yticks(y, change.index)
    ax.set_xlabel("Change in smoothed log-loss against the default random forest (%), lower is better")
    ax.set_title("Twelve settings each, on 15 datasets", pad=26)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 1), ncols=2, handletextpad=0.2)
    fig.savefig(FIGURES / "comparison.png")
    plt.close(fig)


def main():
    FIGURES.mkdir(exist_ok=True)
    table = load()
    comparison = compare(table)
    comparison.to_csv(HERE / "comparison.csv", index=False)
    budget, trees = search_budget(table), tree_counts()
    result = numbers(table, comparison, budget, trees)
    result.to_csv(HERE / "readme_numbers.csv", index=False)
    print(result.round(3).to_string())
    draw_weights()
    draw_alpha(table)
    draw_comparison(comparison)
    draw_tuning(budget, trees)


if __name__ == "__main__":
    main()
