"""Scikit-learn compatible Dirichlet forest estimators."""

from __future__ import annotations

import numpy as np
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, clone
from sklearn.metrics import r2_score
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.utils import check_random_state
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y

from ._utils import adjust_dirichlet_params, prepare_sample_indices, resolve_alpha_vector

__all__ = [
    "DirichletWeightedRFClassifier",
    "DirichletWeightedRFRegressor",
    "DirichletMultinomialBaggingRFClassifier",
    "DirichletMultinomialBaggingRFRegressor",
]


def _validate_n_estimators(n_estimators: int) -> None:
    if int(n_estimators) < 1:
        raise ValueError("n_estimators must be at least 1")


def _canonical_order(X, y, indices):
    """Return a deterministic ordering for samples to stabilise randomness."""

    keys = [np.asarray(indices)]
    keys.append(np.asarray(y))
    X_arr = np.asarray(X)
    if X_arr.ndim == 1:
        keys.append(X_arr)
    else:
        for col in range(X_arr.shape[1] - 1, -1, -1):
            keys.append(X_arr[:, col])
    return np.lexsort(tuple(keys))


def _draw_counts(rng, alpha_vec, n_draws, make_estimator):
    """Draw all bags and tree seeds up front, so the result does not depend on ``n_jobs``."""

    draws = []
    for _ in range(n_draws):
        probs = rng.dirichlet(alpha_vec)
        counts = rng.multinomial(alpha_vec.shape[0], probs).astype(float, copy=False)
        draws.append((counts, make_estimator(rng)))
    return draws


def _counts_per_row(counts, indices, n_samples):
    """Map counts of the reordered, possibly repeated training rows back to the rows of ``X``."""

    return np.bincount(indices, weights=counts, minlength=n_samples).astype(int)


class _BaseForest(BaseEstimator):
    """Shared helpers for Dirichlet-based forests."""

    def __init__(
        self,
        base_estimator=None,
        max_depth=None,
        max_features=None,
        mtry=None,
        random_state=None,
        n_jobs=None,
    ):
        if mtry is not None and max_features is not None:
            # scikit-learn parameter checks may probe with array-valued placeholders;
            # we only error when two concrete values disagree.
            if np.isscalar(mtry) and np.isscalar(max_features) and mtry != max_features:
                raise ValueError("max_features and mtry must match when both are provided")
            if np.isscalar(mtry) != np.isscalar(max_features):
                raise ValueError("max_features and mtry must both be scalars when together")
        self.base_estimator = base_estimator
        self.max_depth = max_depth
        self.max_features = max_features
        self.mtry = mtry
        self._default_max_features = None
        self.random_state = random_state
        self.n_jobs = n_jobs

    def _make_classifier(self, rng) -> DecisionTreeClassifier:
        max_features = self._resolved_max_features()
        if self.base_estimator is None:
            return DecisionTreeClassifier(
                max_depth=self.max_depth,
                max_features=max_features,
                random_state=rng.randint(0, 2**31 - 1),
            )
        est = clone(self.base_estimator)
        overrides = {}
        if self.max_depth is not None:
            overrides["max_depth"] = self.max_depth
        if max_features is not None:
            overrides["max_features"] = max_features
        if overrides:
            est.set_params(**overrides)
        try:
            est.set_params(random_state=rng.randint(0, 2**31 - 1))
        except Exception:
            pass
        return est

    def _make_regressor(self, rng) -> DecisionTreeRegressor:
        max_features = self._resolved_max_features()
        if self.base_estimator is None:
            return DecisionTreeRegressor(
                max_depth=self.max_depth,
                max_features=max_features,
                random_state=rng.randint(0, 2**31 - 1),
            )
        est = clone(self.base_estimator)
        overrides = {}
        if self.max_depth is not None:
            overrides["max_depth"] = self.max_depth
        if max_features is not None:
            overrides["max_features"] = max_features
        if overrides:
            est.set_params(**overrides)
        try:
            est.set_params(random_state=rng.randint(0, 2**31 - 1))
        except Exception:
            pass
        return est

    def _resolved_max_features(self):
        if self.mtry is not None:
            return self.mtry
        if self.max_features is not None:
            return self.max_features
        return self._default_max_features


class DirichletWeightedRFClassifier(ClassifierMixin, _BaseForest):
    """Random forest variant using per-tree Dirichlet weights."""

    def __init__(
        self,
        n_estimators: int = 100,
        alpha: float | np.ndarray = 1.0,
        base_estimator=None,
        max_depth=None,
        max_features=None,
        mtry: int | float | str | None = None,
        random_state=None,
        voting: str = "soft",
        n_jobs=None,
    ) -> None:
        super().__init__(
            base_estimator=base_estimator,
            max_depth=max_depth,
            max_features=max_features,
            mtry=mtry,
            random_state=random_state,
            n_jobs=n_jobs,
        )
        self.n_estimators = n_estimators
        self.alpha = alpha
        self.voting = voting
        if max_features is None and mtry is None:
            self._default_max_features = "sqrt"

    def fit(self, X, y, sample_weight=None):
        X, y = check_X_y(X, y)
        _validate_n_estimators(self.n_estimators)
        rng = check_random_state(self.random_state)
        n_samples = X.shape[0]

        indices, weight_norm = prepare_sample_indices(sample_weight, n_samples)
        X_used = X[indices]
        y_used = y[indices]

        order = _canonical_order(X_used, y_used, indices)
        if order.size:
            indices = indices[order]
            X_used = X_used[order]
            y_used = y_used[order]
            if weight_norm is not None:
                weight_norm = weight_norm[order]

        classes = np.unique(y_used)
        if classes.size < 2:
            raise ValueError(
                "At least two classes with positive weight are required; "
                f"got {classes.size} class{'es' if classes.size != 1 else ''}."
            )
        self.classes_ = classes
        self.n_features_in_ = X_used.shape[1]

        alpha_vec = resolve_alpha_vector(self.alpha, n_samples, indices)
        if weight_norm is not None:
            alpha_vec = adjust_dirichlet_params(alpha_vec, weight_norm)

        dirichlet_draws = [rng.dirichlet(alpha_vec) for _ in range(self.n_estimators)]
        seeds = rng.randint(0, 2**31 - 1, size=self.n_estimators, dtype=np.int64)

        def _fit_one(k):
            local_rng = np.random.RandomState(int(seeds[k]))
            est = self._make_classifier(local_rng)
            est.fit(X_used, y_used, sample_weight=dirichlet_draws[k])
            return est

        self.estimators_ = Parallel(n_jobs=self.n_jobs, prefer="threads")(
            delayed(_fit_one)(k) for k in range(self.n_estimators)
        )
        return self

    def predict_proba(self, X):
        check_is_fitted(self, "estimators_")
        X = check_array(X)
        total = np.zeros((X.shape[0], len(self.classes_)), dtype=float)
        for est in self.estimators_:
            proba = est.predict_proba(X)
            aligned = np.zeros_like(total)
            idx_map = np.searchsorted(self.classes_, est.classes_)
            aligned[:, idx_map] = proba
            total += aligned
        return total / len(self.estimators_)

    def predict(self, X):
        check_is_fitted(self, "estimators_")
        X = check_array(X)
        if self.voting == "hard":
            votes = np.zeros((X.shape[0], len(self.classes_)), dtype=int)
            for est in self.estimators_:
                pred = est.predict(X)
                idx = np.searchsorted(self.classes_, pred)
                votes[np.arange(X.shape[0]), idx] += 1
            winners = votes.argmax(axis=1)
            ties = (votes == votes.max(axis=1, keepdims=True)).sum(axis=1) > 1
            if np.any(ties):
                proba = self.predict_proba(X)
                for i in np.where(ties)[0]:
                    tied = np.flatnonzero(votes[i] == votes[i].max())
                    winners[i] = tied[np.argmax(proba[i, tied])]
            return self.classes_[winners]
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]

    @property
    def feature_importances_(self):
        check_is_fitted(self, "estimators_")
        if not self.estimators_:
            raise AttributeError("No estimators fitted")
        stacked = [
            getattr(est, "feature_importances_", np.zeros(self.n_features_in_))
            for est in self.estimators_
        ]
        return np.mean(stacked, axis=0)


class DirichletWeightedRFRegressor(RegressorMixin, _BaseForest):
    """Random forest regressor using per-tree Dirichlet weights."""

    def __init__(
        self,
        n_estimators: int = 100,
        alpha: float | np.ndarray = 1.0,
        base_estimator=None,
        max_depth=None,
        max_features=None,
        mtry: int | float | str | None = None,
        random_state=None,
        n_jobs=None,
    ) -> None:
        super().__init__(
            base_estimator=base_estimator,
            max_depth=max_depth,
            max_features=max_features,
            mtry=mtry,
            random_state=random_state,
            n_jobs=n_jobs,
        )
        self.n_estimators = n_estimators
        self.alpha = alpha
        if max_features is None and mtry is None:
            self._default_max_features = 1.0

    def fit(self, X, y, sample_weight=None):
        X, y = check_X_y(X, y, y_numeric=True)
        _validate_n_estimators(self.n_estimators)
        rng = check_random_state(self.random_state)
        n_samples = X.shape[0]

        indices, weight_norm = prepare_sample_indices(sample_weight, n_samples)
        X_used = X[indices]
        y_used = y[indices]

        order = _canonical_order(X_used, y_used, indices)
        if order.size:
            indices = indices[order]
            X_used = X_used[order]
            y_used = y_used[order]
            if weight_norm is not None:
                weight_norm = weight_norm[order]
        self.n_features_in_ = X_used.shape[1]

        alpha_vec = resolve_alpha_vector(self.alpha, n_samples, indices)
        if weight_norm is not None:
            alpha_vec = adjust_dirichlet_params(alpha_vec, weight_norm)

        dirichlet_draws = [rng.dirichlet(alpha_vec) for _ in range(self.n_estimators)]
        seeds = rng.randint(0, 2**31 - 1, size=self.n_estimators, dtype=np.int64)

        def _fit_one(k):
            local_rng = np.random.RandomState(int(seeds[k]))
            est = self._make_regressor(local_rng)
            est.fit(X_used, y_used, sample_weight=dirichlet_draws[k])
            return est

        self.estimators_ = Parallel(n_jobs=self.n_jobs, prefer="threads")(
            delayed(_fit_one)(k) for k in range(self.n_estimators)
        )
        return self

    def predict(self, X):
        check_is_fitted(self, "estimators_")
        X = check_array(X)
        preds = [est.predict(X) for est in self.estimators_]
        return np.mean(preds, axis=0)

    @property
    def feature_importances_(self):
        check_is_fitted(self, "estimators_")
        if not self.estimators_:
            raise AttributeError("No estimators fitted")
        stacked = [
            getattr(est, "feature_importances_", np.zeros(self.n_features_in_))
            for est in self.estimators_
        ]
        return np.mean(stacked, axis=0)


class DirichletMultinomialBaggingRFClassifier(ClassifierMixin, _BaseForest):
    """Random forest with Dirichlet–Multinomial bagging.

    With ``oob_score=True`` the fitted model has ``oob_score_`` and
    ``oob_decision_function_``. The latter and each array in ``sample_counts_``
    follow the row order of the ``X`` passed to ``fit``. Rows that were in every
    bag, or that have zero ``sample_weight``, are NaN in ``oob_decision_function_``.
    """

    def __init__(
        self,
        n_estimators: int = 100,
        alpha: float | np.ndarray = 1.0,
        base_estimator=None,
        max_depth=None,
        max_features=None,
        mtry: int | float | str | None = None,
        random_state=None,
        oob_score: bool = False,
        n_jobs=None,
    ) -> None:
        super().__init__(
            base_estimator=base_estimator,
            max_depth=max_depth,
            max_features=max_features,
            mtry=mtry,
            random_state=random_state,
            n_jobs=n_jobs,
        )
        self.n_estimators = n_estimators
        self.alpha = alpha
        self.oob_score = oob_score
        if max_features is None and mtry is None:
            self._default_max_features = "sqrt"

    def fit(self, X, y, sample_weight=None):
        X, y = check_X_y(X, y)
        _validate_n_estimators(self.n_estimators)
        rng = check_random_state(self.random_state)
        n_samples = X.shape[0]

        indices, weight_norm = prepare_sample_indices(sample_weight, n_samples)
        X_used = X[indices]
        y_used = y[indices]

        order = _canonical_order(X_used, y_used, indices)
        if order.size:
            indices = indices[order]
            X_used = X_used[order]
            y_used = y_used[order]
            if weight_norm is not None:
                weight_norm = weight_norm[order]

        classes = np.unique(y_used)
        if classes.size < 2:
            raise ValueError(
                "At least two classes with positive weight are required; "
                f"got {classes.size} class{'es' if classes.size != 1 else ''}."
            )
        self.classes_ = classes
        self.n_features_in_ = X_used.shape[1]

        alpha_vec = resolve_alpha_vector(self.alpha, n_samples, indices)
        if weight_norm is not None:
            alpha_vec = adjust_dirichlet_params(alpha_vec, weight_norm)

        draws = _draw_counts(rng, alpha_vec, self.n_estimators, self._make_classifier)
        in_training = np.zeros(n_samples, dtype=bool)
        in_training[indices] = True

        def _fit_one(counts, est):
            est.fit(X_used, y_used, sample_weight=counts)
            row_counts = _counts_per_row(counts, indices, n_samples)
            if not self.oob_score:
                return est, row_counts, None, None
            rows = np.flatnonzero(in_training & (row_counts == 0))
            if rows.size == 0:
                return est, row_counts, rows, None
            aligned = np.zeros((rows.size, len(self.classes_)), dtype=float)
            aligned[:, np.searchsorted(self.classes_, est.classes_)] = est.predict_proba(X[rows])
            return est, row_counts, rows, aligned

        fitted = Parallel(n_jobs=self.n_jobs, prefer="threads")(
            delayed(_fit_one)(counts, est) for counts, est in draws
        )
        self.estimators_ = [f[0] for f in fitted]
        self.sample_counts_ = [f[1] for f in fitted]

        if self.oob_score:
            oob_sum = np.zeros((n_samples, len(self.classes_)), dtype=float)
            oob_counts = np.zeros(n_samples, dtype=int)
            for _, _, rows, proba in fitted:
                if rows.size:
                    oob_sum[rows] += proba
                    oob_counts[rows] += 1
            has_oob = oob_counts > 0
            if not np.any(has_oob):
                raise ValueError(
                    "oob_score=True but there are no out-of-bag samples; increase n_estimators"
                )
            oob_df = np.full((n_samples, len(self.classes_)), np.nan, dtype=float)
            oob_df[has_oob] = oob_sum[has_oob] / oob_counts[has_oob, None]
            self.oob_decision_function_ = oob_df
            preds = self.classes_[np.argmax(oob_df[has_oob], axis=1)]
            self.oob_score_ = float(np.mean(preds == y[has_oob]))

        return self

    def predict_proba(self, X):
        check_is_fitted(self, "estimators_")
        X = check_array(X)
        total = np.zeros((X.shape[0], len(self.classes_)), dtype=float)
        for est in self.estimators_:
            proba_est = est.predict_proba(X)
            aligned = np.zeros_like(total)
            idx_map = np.searchsorted(self.classes_, est.classes_)
            aligned[:, idx_map] = proba_est
            total += aligned
        return total / len(self.estimators_)

    def predict(self, X):
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]

    @property
    def feature_importances_(self):
        check_is_fitted(self, "estimators_")
        if not self.estimators_:
            raise AttributeError("No estimators fitted")
        stacked = [
            getattr(est, "feature_importances_", np.zeros(self.n_features_in_))
            for est in self.estimators_
        ]
        return np.mean(stacked, axis=0)


class DirichletMultinomialBaggingRFRegressor(RegressorMixin, _BaseForest):
    """Regression counterpart of the Dirichlet–Multinomial bagging forest.

    ``oob_prediction_`` and ``sample_counts_`` follow the row order of the ``X``
    passed to ``fit``.
    """

    def __init__(
        self,
        n_estimators: int = 100,
        alpha: float | np.ndarray = 1.0,
        base_estimator=None,
        max_features=None,
        max_depth=None,
        mtry: int | float | str | None = None,
        random_state=None,
        oob_score: bool = False,
        n_jobs=None,
    ) -> None:
        super().__init__(
            base_estimator=base_estimator,
            max_depth=max_depth,
            max_features=max_features,
            mtry=mtry,
            random_state=random_state,
            n_jobs=n_jobs,
        )
        self.n_estimators = n_estimators
        self.alpha = alpha
        self.oob_score = oob_score
        if max_features is None and mtry is None:
            self._default_max_features = 1.0

    def fit(self, X, y, sample_weight=None):
        X, y = check_X_y(X, y, y_numeric=True)
        _validate_n_estimators(self.n_estimators)
        rng = check_random_state(self.random_state)
        n_samples = X.shape[0]

        indices, weight_norm = prepare_sample_indices(sample_weight, n_samples)
        X_used = X[indices]
        y_used = y[indices]

        order = _canonical_order(X_used, y_used, indices)
        if order.size:
            indices = indices[order]
            X_used = X_used[order]
            y_used = y_used[order]
            if weight_norm is not None:
                weight_norm = weight_norm[order]
        self.n_features_in_ = X_used.shape[1]

        alpha_vec = resolve_alpha_vector(self.alpha, n_samples, indices)
        if weight_norm is not None:
            alpha_vec = adjust_dirichlet_params(alpha_vec, weight_norm)

        draws = _draw_counts(rng, alpha_vec, self.n_estimators, self._make_regressor)
        in_training = np.zeros(n_samples, dtype=bool)
        in_training[indices] = True

        def _fit_one(counts, est):
            est.fit(X_used, y_used, sample_weight=counts)
            row_counts = _counts_per_row(counts, indices, n_samples)
            if not self.oob_score:
                return est, row_counts, None, None
            rows = np.flatnonzero(in_training & (row_counts == 0))
            return est, row_counts, rows, est.predict(X[rows]) if rows.size else None

        fitted = Parallel(n_jobs=self.n_jobs, prefer="threads")(
            delayed(_fit_one)(counts, est) for counts, est in draws
        )
        self.estimators_ = [f[0] for f in fitted]
        self.sample_counts_ = [f[1] for f in fitted]

        if self.oob_score:
            oob_sum = np.zeros(n_samples, dtype=float)
            oob_counts = np.zeros(n_samples, dtype=int)
            for _, _, rows, pred in fitted:
                if rows.size:
                    oob_sum[rows] += pred
                    oob_counts[rows] += 1
            has_oob = oob_counts > 0
            if not np.any(has_oob):
                raise ValueError(
                    "oob_score=True but there are no out-of-bag samples; increase n_estimators"
                )
            oob_pred = np.full(n_samples, np.nan, dtype=float)
            oob_pred[has_oob] = oob_sum[has_oob] / oob_counts[has_oob]
            self.oob_prediction_ = oob_pred
            self.oob_score_ = r2_score(y[has_oob], oob_pred[has_oob])

        return self

    def predict(self, X):
        check_is_fitted(self, "estimators_")
        X = check_array(X)
        preds = [est.predict(X) for est in self.estimators_]
        return np.mean(preds, axis=0)

    @property
    def feature_importances_(self):
        check_is_fitted(self, "estimators_")
        if not self.estimators_:
            raise AttributeError("No estimators fitted")
        stacked = [
            getattr(est, "feature_importances_", np.zeros(self.n_features_in_))
            for est in self.estimators_
        ]
        return np.mean(stacked, axis=0)


def _oob_mask_from_counts(sample_counts, n_samples):
    """Return a (n_estimators, n_samples) OOB mask from per-tree counts."""

    if sample_counts is None:
        raise AttributeError("sample_counts_ is None; Dirichlet–Multinomial counts unavailable")
    mask = np.zeros((len(sample_counts), n_samples), dtype=bool)
    for k, counts in enumerate(sample_counts):
        mask[k] = np.asarray(counts) == 0
    return mask
