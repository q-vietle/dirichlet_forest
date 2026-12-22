# Dirichlet Forest

**A random forest that resamples the training data more flexibly.** An ordinary random forest gives each tree a bootstrap sample. Here each tree gets random Dirichlet weights instead, and one number, `alpha`, controls how different the trees are.

Paper: Quoc Viet Le and Joonha Park, *Improving the Predictive Performance of Bootstrap Aggregating by Dirichlet Resampling*, [arXiv:2609.21454](https://arxiv.org/abs/2609.21454).

<p align="center"><img src="results/figures/weights.png" width="820" alt="Weights of 40 training rows in one tree: whole numbers for a bootstrap, uneven Dirichlet weights for a small alpha, almost equal ones for a large alpha"></p>

A small `alpha` lets a few rows dominate each tree. A large one gives every row almost the same weight, as if nothing were resampled.

## Does it help?

On 15 public classification datasets with 10 random splits each, compared with scikit-learn's random forest:

| Method | Better probabilities (log-loss) | Better accuracy | Mean accuracy gain |
|---|---:|---:|---:|
| **Dirichlet weights (DW)** | **12 of 15 datasets** | 10 of 15 (3 worse, 2 tied) | under 0.1 points |
| Dirichlet-multinomial bags (DM) | 7 of 15 | 7 of 15 | under 0.1 points |

The gain is in the predicted probabilities. Accuracy barely changes, and Extra Trees has the higher accuracy on 10 of the 15. DM is no better than an ordinary forest.

## Or would no bootstrap do the same?

A large `alpha` is almost the same as switching the bootstrap off. Is that all there is to the gain?

<p align="center"><img src="results/figures/against_no_bootstrap.png" width="760" alt="Change in log-loss on 15 datasets for a forest without bootstrap and for Dirichlet weights"></p>

On about half of the datasets, such as digits and letters, it does. The method adds nothing there that `bootstrap=False` would not. On the others, switching the bootstrap off is a gamble: the loss doubles on `iris` and rises by 72% on `page_blocks` and 37% on `adult`. With Dirichlet weights the worst case is 6% (`glass`, 214 rows).

<p align="center"><img src="results/figures/alpha.png" width="820" alt="Log-loss against alpha for three datasets. The best alpha is large for pendigits, in between for phoneme and small for adult"></p>

That is the use of the method: one dial from very different trees to no resampling at all, set by the data. An ordinary forest offers only two points on it.

`alpha` is chosen for each split using only the other nine ([script](results/crossfit_alpha.py), [table](results/crossfit_alpha.csv)). Taking the best `alpha` after seeing every result, as in `results/best_alpha.csv`, makes DW look better: 14 of 15 on log-loss and 12 of 15 on accuracy. The ten splits reuse the same data, so the comparison is still not fully independent.

## What is in the package

- Classifiers and regressors that work anywhere a scikit-learn forest does, including pipelines and grid search
- Parallel training, sample weights, feature importances, and out-of-bag scores for DM
- Automated tests, including scikit-learn's own estimator checks

## Environment Setup

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e '.[dev,test]'
```

To install directly from GitHub without cloning locally, run:

```bash
python -m pip install git+https://github.com/q-vietle/dirichlet_forest.git
```

## Running the Algorithms

### Dirichlet-Weighted Random Forest

```python
from sklearn.datasets import make_classification
from dirichlet_forest import DirichletWeightedRFClassifier

X, y = make_classification(random_state=0)

model = DirichletWeightedRFClassifier(
    n_estimators=200,
    alpha=1.0,
    max_features="sqrt",
    random_state=0,
)
model.fit(X, y)
proba = model.predict_proba(X)
```

### Dirichlet-Multinomial Bagging Random Forest

```python
from sklearn.datasets import make_classification
from dirichlet_forest import DirichletMultinomialBaggingRFClassifier

X, y = make_classification(random_state=0)

model = DirichletMultinomialBaggingRFClassifier(
    n_estimators=200,
    alpha=0.5,
    max_features="sqrt",
    random_state=0,
    oob_score=True,
)
model.fit(X, y)
oob_score = model.oob_score_
```

Both estimators expose the standard scikit-learn API: `fit`, `predict`, `predict_proba`, and `feature_importances_`. They accept non-negative `sample_weight` during fitting and honour `n_jobs` for parallel tree training.

Leaving both `max_features` and `mtry` unset makes the classifiers behave like `sklearn.ensemble.RandomForestClassifier` (`max_features="sqrt"`) and the regressors like `RandomForestRegressor` (`max_features=1.0`).

## Tests

```bash
pytest
```

The scikit-learn compatibility checks can be run separately with:

```bash
pytest tests/test_estimator_checks.py
```

## Citation

If you use this package, please cite the [preprint](https://arxiv.org/abs/2609.21454):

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
