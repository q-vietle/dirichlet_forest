"""Fair comparison: choose alpha without looking at the run that is scored.

`best_alpha.csv` reports each method at the alpha that scored best over all ten runs,
which favours a method with a setting to tune. Here alpha for one run is the value
that did best on the other nine. Reads summary.csv, writes crossfit_alpha.csv.
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def main():
    results = pd.read_csv(HERE / "summary.csv")
    rows = []
    for (dataset, n), g in results.groupby(["dataset", "n"]):
        for metric, sign in [("accuracy", 1), ("logloss", -1)]:
            row = {"dataset": dataset, "n": n, "metric": metric}
            for method in ["RF-bootstrap", "ET"]:
                row[method] = g.loc[g.method == method, metric].mean()
            for method in ["DW", "DM"]:
                runs = g[g.method == method].pivot_table(index="seed", columns="alpha", values=metric)
                row[method] = np.mean([runs.loc[k, (sign * runs.drop(k).mean()).idxmax()] for k in runs.index])
            rows.append(row)
    table = pd.DataFrame(rows).sort_values(["metric", "dataset"])
    table.to_csv(HERE / "crossfit_alpha.csv", index=False)
    for metric, sign in [("accuracy", 1), ("logloss", -1)]:
        t = table[table.metric == metric]
        for method in ["DW", "DM"]:
            gain = sign * (t[method] - t["RF-bootstrap"])
            print(f"{method} against RF, {metric}: better on {(gain > 1e-9).sum()}, worse on {(gain < -1e-9).sum()} of "
                  f"{len(t)} datasets, mean gain {gain.mean():.4f}")


if __name__ == "__main__":
    main()
