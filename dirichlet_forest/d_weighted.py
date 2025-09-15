# d_weighted.py
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, clone
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.utils import check_random_state
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted


def _is_int_like_nonneg(sw):
    sw = np.asarray(sw, dtype=float)
    return sw.ndim == 1 and np.all(sw >= 0) and np.allclose(sw, np.round(sw))


def _has_duplicate_rows(X):
    try:
        _, counts = np.unique(X, axis=0, return_counts=True)
        return np.any(counts > 1)
    except Exception:
        return False


# --------------------------- Classifier ---------------------------
class DirichletWeightedRFClassifier(ClassifierMixin, BaseEstimator):
    def __init__(self, n_estimators=100, alpha=1.0, base_estimator=None,
                 max_depth=None, random_state=None, voting="soft"):
        self.n_estimators = n_estimators
        self.alpha = alpha
        self.base_estimator = base_estimator
        self.max_depth = max_depth
        self.random_state = random_state
        self.voting = voting

    def fit(self, X, y, sample_weight=None):
        X, y = check_X_y(X, y)
        rng = check_random_state(self.random_state)
        n = X.shape[0]

        self.classes_, y_idx = np.unique(y, return_inverse=True)

        sw = None
        if sample_weight is not None:
            sw = np.asarray(sample_weight, dtype=float)
            if sw.shape[0] != n:
                raise ValueError("sample_weight length mismatch")
            if np.any(sw < 0):
                raise ValueError("sample_weight must be >= 0")
            cls_sum = np.bincount(y_idx, weights=sw, minlength=len(self.classes_))
            if np.count_nonzero(cls_sum) < 2:
                raise ValueError("At least two classes with non-zero sample_weight are required.")

        disable_dirichlet = (sw is not None and _is_int_like_nonneg(sw)) or (sw is None and _has_duplicate_rows(X))

        self.n_features_in_ = X.shape[1]
        self.estimators_ = []

        if not disable_dirichlet and sw is None:
            if np.isscalar(self.alpha):
                base_a = np.full(n, float(self.alpha))
            else:
                base_a = np.asarray(self.alpha, dtype=float)
                if base_a.shape[0] != n:
                    raise ValueError("alpha array must have length n_samples")
                if np.any(base_a <= 0):
                    raise ValueError("alpha must be > 0")

        for _ in range(self.n_estimators):
            if disable_dirichlet:
                sw_tree = sw
            else:
                w = check_random_state(rng).dirichlet(base_a)
                sw_tree = w

            base = self.base_estimator or DecisionTreeClassifier(
                max_depth=self.max_depth,
                random_state=rng.randint(0, 2**31 - 1),
            )
            est = clone(base)
            est.fit(X, y, sample_weight=sw_tree)
            self.estimators_.append(est)
        return self

    def predict_proba(self, X):
        check_is_fitted(self, "estimators_")
        X = check_array(X)
        return sum(e.predict_proba(X) for e in self.estimators_) / len(self.estimators_)

    def predict(self, X):
        check_is_fitted(self, "estimators_")
        X = check_array(X)
        if self.voting == "hard":
            n_samples = X.shape[0]
            n_classes = len(self.classes_)
            vote_counts = np.zeros((n_samples, n_classes), dtype=int)
            for est in self.estimators_:
                pred = est.predict(X)
                idx = np.searchsorted(self.classes_, pred)
                vote_counts[np.arange(n_samples), idx] += 1
            winners = vote_counts.argmax(axis=1)
            ties = (vote_counts == vote_counts.max(axis=1, keepdims=True)).sum(axis=1) > 1
            if np.any(ties):
                proba = sum(e.predict_proba(X) for e in self.estimators_) / len(self.estimators_)
                for i in np.where(ties)[0]:
                    tied = np.flatnonzero(vote_counts[i] == vote_counts[i].max())
                    winners[i] = tied[np.argmax(proba[i, tied])]
            return self.classes_[winners]
        else:
            proba = self.predict_proba(X)
            return self.classes_[np.argmax(proba, axis=1)]

    @property
    def feature_importances_(self):
        arr = [getattr(e, "feature_importances_", np.zeros(self.n_features_in_))
               for e in self.estimators_]
        return np.mean(arr, axis=0)


# --------------------------- Regressor ---------------------------
class DirichletWeightedRFRegressor(RegressorMixin, BaseEstimator):
    def __init__(self, n_estimators=100, alpha=1.0, base_estimator=None,
                 max_depth=None, random_state=None):
        self.n_estimators = n_estimators
        self.alpha = alpha
        self.base_estimator = base_estimator
        self.max_depth = max_depth
        self.random_state = random_state

    def fit(self, X, y, sample_weight=None):
        X, y = check_X_y(X, y, y_numeric=True)
        rng = check_random_state(self.random_state)
        n = X.shape[0]

        sw = None
        if sample_weight is not None:
            sw = np.asarray(sample_weight, dtype=float)
            if sw.shape[0] != n:
                raise ValueError("sample_weight length mismatch")
            if np.any(sw < 0):
                raise ValueError("sample_weight must be >= 0")
            if np.sum(sw) == 0:
                raise ValueError("All samples have zero weight.")

        # If sample_weight is a non-negative integer ⇒ replicate data, drop sample_weight
        if sw is not None and _is_int_like_nonneg(sw):
            counts = sw.astype(int)
            idx = np.repeat(np.arange(n), counts)
            X_used, y_used, sw_used = X[idx], y[idx], None
        else:
            X_used, y_used, sw_used = X, y, sw

        self.n_features_in_ = X.shape[1]
        self.estimators_ = []

        # Disable Dirichlet if there is sample_weight (integer) or data has been duplicated
        disable_dirichlet = (sw_used is not None) or _has_duplicate_rows(X_used)

        if not disable_dirichlet and sw_used is None:
            n_eff = X_used.shape[0]
            if np.isscalar(self.alpha):
                base_a = np.full(n_eff, float(self.alpha))
            else:
                base_a = np.asarray(self.alpha, dtype=float)
                if base_a.shape[0] != n_eff:
                    raise ValueError("alpha array must have length n_samples")
                if np.any(base_a <= 0):
                    raise ValueError("alpha must be > 0")

        for _ in range(self.n_estimators):
            if disable_dirichlet:
                sw_tree = sw_used
            else:
                sw_tree = rng.dirichlet(base_a)

            base = self.base_estimator or DecisionTreeRegressor(
                max_depth=self.max_depth,
                random_state=rng.randint(0, 2**31 - 1),
            )
            est = clone(base)
            est.fit(X_used, y_used, sample_weight=sw_tree)
            self.estimators_.append(est)
        return self


    def predict(self, X):
        check_is_fitted(self, "estimators_")
        X = check_array(X)
        preds = [e.predict(X) for e in self.estimators_]
        return np.mean(preds, axis=0)

    @property
    def feature_importances_(self):
        arr = [getattr(e, "feature_importances_", np.zeros(self.n_features_in_))
               for e in self.estimators_]
        return np.mean(arr, axis=0)

