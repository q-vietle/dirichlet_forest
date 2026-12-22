# Dirichlet Forest

Dirichlet Forest is a random forest that you tune through one number. Every tree sees all the training rows, with random weights drawn from a Dirichlet distribution, and `alpha` sets how uneven those weights are. In practice:

1. Try about six values of `alpha`. The function `alpha_grid` gives the range.
2. Set `n_estimators` as high as your time allows.
3. Leave the tree parameters at their defaults.

On 15 public classification datasets, tuning `alpha` alone lowers log-loss by 8% compared with a default random forest (95% CI 4% to 12%). A random search over four parameters of an ordinary random forest needs about 20 tries to get as far.

<p align="center"><img src="results/figures/tuning.png" width="860" alt="Left: change in smoothed log-loss against the number of settings tried. Dirichlet weights reach their full gain after about six values of alpha, and a random search over four random forest parameters takes many more tries. Right: the Brier score falls with the number of trees and is nearly flat after 200."></p>

The package follows the scikit-learn API and accompanies the preprint by Quoc Viet Le and Joonha Park, [Improving the Predictive Performance of Bootstrap Aggregating by Dirichlet Resampling](https://arxiv.org/abs/2609.21454).

## Quick start

```bash
pip install git+https://github.com/q-vietle/dirichlet_forest.git
```

```python
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import GridSearchCV
from dirichlet_forest import DirichletWeightedRFClassifier, alpha_grid

X, y = load_breast_cancer(return_X_y=True)
search = GridSearchCV(
    DirichletWeightedRFClassifier(n_estimators=200, random_state=0, n_jobs=-1),
    {"alpha": alpha_grid(int(0.8 * len(X)), num=6)},  # rows in a training fold with cv=5
    scoring="neg_log_loss",
    cv=5,
)
search.fit(X, y)
search.best_params_
```

There is a classifier and a regressor for each of two methods, `DirichletWeightedRF` and `DirichletMultinomialBaggingRF`. They support `sample_weight`, feature importances, pipelines and parallel training with `n_jobs`. The tests include scikit-learn's own estimator checks.

## Why tune the weights

The prediction of a random forest is a weighted average of the training responses ([Lin and Jeon, 2006](https://doi.org/10.1198/016214505000001230); [Meinshausen, 2006](https://jmlr.org/papers/v7/meinshausen06a.html)). For Dirichlet weights `p` and `B` trees, training row `i` counts at a new point `x` with weight

```math
w_i(x) = \frac{1}{B} \sum_{b=1}^{B} \frac{p_{bi} \, 1\{x_i \in L_b(x)\}}{\sum_j p_{bj} \, 1\{x_j \in L_b(x)\}}
```

where $L_b(x)$ is the leaf of tree `b` that contains `x`. Depth, the number of features per split and resampling all act on the forest through these weights. The bootstrap fixes one distribution for `p`. Here `alpha` moves it continuously, from a few dominant rows per tree to nearly equal weights, so one number does much of the work that is otherwise spread over several parameters.

<p align="center"><img src="results/figures/weights.png" width="820" alt="Weights of 40 training rows in one tree: whole numbers for a bootstrap, a few large weights for alpha 0.1, moderate variation for alpha 1 and nearly equal weights for alpha 20"></p>

This explains why `alpha` is a good first parameter. Whether it is enough on a given dataset is a question for data, and the results below include four datasets where it is not.

## The two settings

**`alpha`.** The preprint gives a finite-sample bound that limits the search. For `n` training rows, a Dirichlet draw `p` and equal weights `u`,

```
E ||p - u||^2 = (n - 1) / (n (n alpha + 1))
```

The average distance is therefore at most `eps` once `alpha` reaches `(n - 1) / (n^2 eps^2) - 1 / n`. Beyond that point the weights are equal up to this tolerance. `alpha_grid(n)` returns values on a log scale up to this bound, with `eps = 0.01` by default.

<p align="center"><img src="results/figures/alpha.png" width="820" alt="Change in smoothed log-loss against alpha for pendigits, phoneme and adult. The loss falls toward the no-bootstrap forest on the first two and has a minimum at a small alpha on adult"></p>

The best value depends on the data. On `pendigits` and `phoneme` large values work best, and the forest behaves like one without resampling. On `adult` that increases the loss, and the best `alpha` is near 0.02.

**`n_estimators`.** This one does not need a search. For the Brier score and the log-loss, more trees do not make a forest worse on average, and [Probst and Boulesteix (2018)](https://jmlr.org/papers/v18/17-269.html) recommend as many as the computing time allows. In these experiments the Brier score of 200 trees is within 1% of that of 800.

## Results

Each dataset is split ten times into 80% training and 20% test rows, and every forest has 200 trees. Settings are chosen without looking at the split that is scored: for each split, the setting is the one that did best on the other nine.

- **Dirichlet weights:** 12 values of `alpha`, nothing else.
- **Random forest, bootstrap tuned:** 12 settings. Bootstrap on, bootstrap off, and `max_samples` from 0.05 to 0.9.
- **Random forest, wide search:** those 12 and 24 random settings of `max_features`, `min_samples_leaf`, `max_depth` and the bootstrap.

Effect of Dirichlet weights, averaged over datasets, with 95% confidence intervals:

| Metric | Default random forest | Bootstrap tuned | Wide search | Extra Trees (default) |
|---|---:|---:|---:|---:|
| Log-loss | -14% (-21 to -7) | -3% (-8 to 2) | 2% (-3 to 8) | -5% (-19 to 12) |
| Smoothed log-loss | -8% (-12 to -4) | 0% (-2 to 2) | 4% (-1 to 8) | -2% (-9 to 6) |
| Brier score | -8% (-15 to -1) | -1% (-6 to 5) | 2% (-5 to 9) | 4% (-9 to 19) |
| AUROC, points | 0.24 (0.04 to 0.43) | 0.05 (-0.10 to 0.20) | 0.06 (-0.16 to 0.28) | 0.34 (-0.25 to 0.94) |
| Accuracy, points | 0.23 (-0.14 to 0.59) | 0.15 (-0.21 to 0.52) | 0.17 (-0.29 to 0.62) | 0.16 (-0.28 to 0.60) |

Log-loss is sensitive to a few rows: an unpruned forest can give the true class a probability of zero, which scikit-learn scores as a loss of about 36. The smoothed version adds one vote shared equally by the classes. It is the one used in the figures and in the first paragraph.

<p align="center"><img src="results/figures/comparison.png" width="760" alt="Change in smoothed log-loss against the default random forest on 15 datasets, for a random forest with tuned bootstrap settings and for tuned Dirichlet weights. The two are close on most datasets"></p>

Dirichlet weights give better probabilities than a default random forest on 13 of 15 datasets. Tuning the bootstrap of an ordinary forest does equally well with the same number of tries. The wide search, with three times as many, lowers the loss by 11%, and most of its extra gain comes from the four datasets in the next table. The difference in accuracy is small and uncertain for all of them.

**When to tune a second parameter.** Four of the datasets are about recognizing letters and digits, and there `alpha` alone is not enough. Raising `max_features` from the square root to half of the features, with a large `alpha`, lowers the loss much further:

| Change in smoothed log-loss | `digits` | `optdigits` | `pendigits` | `letter` |
|---|---:|---:|---:|---:|
| `alpha` alone | -16% | -13% | -15% | -13% |
| Random forest, wide search | -27% | -29% | -17% | -18% |
| `alpha` and tree parameters | -29% | -31% | -25% | -21% |

On the other eleven datasets, tuning the tree parameters on top of `alpha` lowers the loss by 0.7% on average (95% CI from 1.7% lower to 0.4% higher), which is hardly worth the search. I grouped the datasets this way after seeing the results. A likely reason for the difference is that one pixel or pen position says little by itself, so a split benefits from more candidates.

## Two ways to use the draw

- **Dirichlet weights (DW)** pass the draw to the tree as sample weights. With `alpha = 1` this is the Bayesian bootstrap of Rubin (1981), as used in [Bayesian forests](https://proceedings.mlr.press/v37/matthew15.html). This is the version described above.
- **Dirichlet-multinomial bags (DM)** use the draw as probabilities and then sample `n` rows with replacement. Rows that are not drawn are out of bag, so an out-of-bag score is available with `oob_score=True`. As `alpha` grows, DM approaches the ordinary bootstrap. On these datasets it performs like the default random forest: smoothed log-loss differs by 1% (95% CI -1% to 4%).

## Limits

- The ten splits of a dataset share rows, so the intervals describe variation between datasets. The tuned settings are chosen separately for each metric.
- The random search uses one broad range for every dataset. A range chosen by someone who knows the data would need fewer tries.
- For large `n` the bound with `eps = 0.01` allows less even weights. The largest `alpha` was the best one on 7 of 15 datasets, so a smaller `eps` is worth trying when that happens.
- At the smallest `alpha` in the experiments (`n alpha = 0.01`), 44 of 3,600 Dirichlet fits failed because all weights underflowed to zero. `alpha_grid` starts at `n alpha = 1`.
- AUROC leaves out `ecoli`, where some test sets lack a class. The regressors are tested but not benchmarked. In regression the size of the leaves matters more, as Lin and Jeon point out, so tune `min_samples_leaf` there as well.
- The preprint draws ten random values of `alpha` and reports the best result for each dataset, so its values differ slightly from these.

## Reproducing the results

```bash
git clone https://github.com/q-vietle/dirichlet_forest.git
cd dirichlet_forest
pip install -e '.[test,experiments]'
pytest
python run_dirichlet_forest_grid.py --workers 4   # downloads the data; about 30 minutes on 4 cores
python run_parameter_search.py --workers 4        # the wide search; about two hours
python results/readme_figures.py                  # figures and results/readme_numbers.csv
```

The saved results use Python 3.12, scikit-learn 1.10.0 and NumPy 2.5.5. Dirichlet draws can differ slightly between platforms. [All fits](results/summary.csv) · [Wide search](results/parameter_search.csv) · [Number of trees](results/tree_counts.csv) · [Means by dataset](results/comparison.csv) · [Numbers quoted here](results/readme_numbers.csv)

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
