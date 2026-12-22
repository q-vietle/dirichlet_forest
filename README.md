# Dirichlet Forest

Dirichlet Forest is a Python package of random forests that use Dirichlet resampling in place of the bootstrap. One parameter, `alpha`, sets how unequal the training rows are within each tree, from a few dominant rows to nearly equal weights. The estimators follow the scikit-learn API. On 15 public classification datasets, the weighted version reduces log-loss by 14% compared with a default random forest (95% CI 7% to 21%), or by 8% once zero probabilities are smoothed (4% to 12%). A random forest whose bootstrap settings are tuned does about as well.

The package accompanies the preprint by Quoc Viet Le and Joonha Park, [Improving the Predictive Performance of Bootstrap Aggregating by Dirichlet Resampling](https://arxiv.org/abs/2609.21454).

## How it works

An ordinary random forest gives each tree a bootstrap sample, which amounts to whole-number weights for the training rows. Here the weights come from a symmetric Dirichlet distribution with concentration `alpha`.

<p align="center"><img src="results/figures/weights.png" width="820" alt="Weights of 40 training rows in one tree: whole numbers for a bootstrap, a few large weights for alpha 0.1, moderate variation for alpha 1 and nearly equal weights for alpha 20"></p>

- **Dirichlet weights (DW)** pass the draw to the tree as sample weights. Every row has a positive weight in every tree. With `alpha = 1` this is the Bayesian bootstrap of Rubin (1981), as used in [Bayesian forests](https://proceedings.mlr.press/v37/matthew15.html). As `alpha` grows, DW approaches a forest without resampling.
- **Dirichlet-multinomial bags (DM)** use the draw as probabilities and then sample `n` rows with replacement. Rows that are not drawn are out of bag, so an out-of-bag score is available. As `alpha` grows, DM approaches the ordinary bootstrap.

## Choosing alpha

The preprint gives a finite-sample bound that limits the search. For `n` training rows, a Dirichlet draw `p` and equal weights `u`,

```
E ||p - u||^2 = (n - 1) / (n (n alpha + 1))
```

The average distance is therefore at most `eps` once `alpha` reaches `(n - 1) / (n^2 eps^2) - 1 / n`. Beyond that point the weights are equal up to this tolerance, which gives the search an upper end. `alpha_grid(n)` returns values on a log scale up to this bound, with `eps = 0.01` by default:

```python
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import GridSearchCV
from dirichlet_forest import DirichletWeightedRFClassifier, alpha_grid

X, y = load_breast_cancer(return_X_y=True)
search = GridSearchCV(
    DirichletWeightedRFClassifier(n_estimators=200, random_state=0, n_jobs=-1),
    {"alpha": alpha_grid(int(0.8 * len(X)))},  # size of a training fold with cv=5
    scoring="neg_log_loss",
    cv=5,
)
search.fit(X, y)
search.best_params_
```

## Install and use

```bash
pip install git+https://github.com/q-vietle/dirichlet_forest.git
```

```python
from sklearn.model_selection import train_test_split
from dirichlet_forest import DirichletMultinomialBaggingRFClassifier

X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)
model = DirichletMultinomialBaggingRFClassifier(
    n_estimators=200, alpha=1.0, oob_score=True, random_state=0, n_jobs=-1
)
model.fit(X_train, y_train)
model.oob_score_
model.predict_proba(X_test)
```

There is a classifier and a regressor for each method: `DirichletWeightedRFClassifier`, `DirichletWeightedRFRegressor`, `DirichletMultinomialBaggingRFClassifier` and `DirichletMultinomialBaggingRFRegressor`. They support `sample_weight`, feature importances, pipelines and parallel training with `n_jobs`. The tests include scikit-learn's own estimator checks.

## Evidence

Each of the 15 datasets is split ten times into 80% training and 20% test rows, and every forest has 200 trees. Log-loss is sensitive to a few rows: an unpruned forest can give the true class a probability of zero, which scikit-learn scores as a loss of about 36. A smoothed log-loss, which adds one vote shared equally by the classes, is reported next to it.

<p align="center"><img src="results/figures/alpha.png" width="820" alt="Change in smoothed log-loss against alpha for pendigits, phoneme and adult. The loss falls toward the no-bootstrap forest on the first two and has a minimum at a small alpha on adult"></p>

The best value of `alpha` depends on the data. On `pendigits` and `phoneme` large values work best, and DW behaves like a forest without the bootstrap. On `adult` turning the bootstrap off increases the loss, and DW does best at an `alpha` near 0.02.

A method with a tuning parameter needs a fair comparison. For each split, `alpha` is the value that did best on the other nine. The random forest receives the same treatment, with 12 candidates as well: bootstrap on, bootstrap off, and `max_samples` from 0.05 to 0.9.

<p align="center"><img src="results/figures/comparison.png" width="760" alt="Change in smoothed log-loss against the default random forest on 15 datasets, for a tuned random forest and for tuned Dirichlet weights. The two are close on most datasets"></p>

Effect of DW, averaged over datasets, with 95% confidence intervals:

| Metric | Default random forest | Tuned random forest | Extra Trees (default) |
|---|---:|---:|---:|
| Log-loss | -14% (-21 to -7) | -3% (-8 to 2) | -5% (-19 to 12) |
| Smoothed log-loss | -8% (-12 to -4) | 0% (-2 to 2) | -2% (-9 to 6) |
| Brier score | -8% (-15 to -1) | -1% (-6 to 5) | 4% (-9 to 19) |
| AUROC, points | 0.24 (0.04 to 0.43) | 0.05 (-0.10 to 0.20) | 0.34 (-0.25 to 0.94) |
| Accuracy, points | 0.23 (-0.14 to 0.59) | 0.15 (-0.21 to 0.52) | 0.16 (-0.28 to 0.60) |

DW gives better probabilities than a default random forest. Smoothed log-loss is lower on 13 of 15 datasets, and AUROC is higher on 12 of 14. The difference in accuracy is small and uncertain.

Tuning the bootstrap of an ordinary forest gives the same improvement, 8% in smoothed log-loss. DW reaches it with one continuous parameter and keeps every row in every tree. Fitting takes about as long as a default forest.

DM performs like the default random forest on these datasets. Its smoothed log-loss differs by 1% (95% CI -1% to 4%).

## Limits

- The ten splits of a dataset share rows, so the intervals describe variation between datasets. The tuned settings are chosen separately for each metric.
- For large `n` the bound with `eps = 0.01` allows less even weights. The largest `alpha` was the best one on 7 of 15 datasets, so a smaller `eps` is worth trying when that happens.
- At the smallest `alpha` in the experiments (`n alpha = 0.01`), 44 of 3,600 Dirichlet fits failed because all weights underflowed to zero. `alpha_grid` starts at `n alpha = 1`.
- AUROC leaves out `ecoli`, where some test sets lack a class. The regressors are tested but not benchmarked.
- The preprint draws ten random values of `alpha` and reports the best result for each dataset, so its DW and DM values differ slightly from these.

## Reproducing the results

```bash
git clone https://github.com/q-vietle/dirichlet_forest.git
cd dirichlet_forest
pip install -e '.[test,experiments]'
pytest
python run_dirichlet_forest_grid.py --workers 4   # downloads the data; about 30 minutes on 4 cores
python results/readme_figures.py                  # figures and results/readme_numbers.csv
```

The saved results use Python 3.12, scikit-learn 1.10.0 and NumPy 2.5.5. Dirichlet draws can differ slightly between platforms. [All fits](results/summary.csv) · [Means by dataset](results/comparison.csv) · [Numbers quoted here](results/readme_numbers.csv)

## Citation

```bibtex
@misc{le2026dirichlet,
  title         = {Improving the Predictive Performance of Bootstrap Aggregating by Dirichlet Resampling},
  author        = {Le, Quoc Viet and Park, Joonha},
  year          = {2026},
  eprint        = {2609.21454},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2609.21454}
}
```
