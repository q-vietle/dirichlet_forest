# dm_bagging.py
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, clone
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted
from sklearn.utils import check_random_state
from sklearn.metrics import r2_score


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
class DirichletMultinomialBaggingRFClassifier(ClassifierMixin, BaseEstimator):
    def __init__(self, n_estimators=100, alpha=1.0, base_estimator=None,
                 max_depth=None, random_state=None, oob_score=False):
        self.n_estimators = n_estimators
        self.alpha = alpha
        self.base_estimator = base_estimator
        self.max_depth = max_depth
        self.random_state = random_state
        self.oob_score = oob_score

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

        disable_dm = (sw is not None and _is_int_like_nonneg(sw)) or (sw is None and _has_duplicate_rows(X))
        if self.oob_score and disable_dm:
            raise ValueError("oob_score=True chỉ hỗ trợ khi dùng Dirichlet–Multinomial bagging (không dùng integer-like sample_weight và không pre-duplicate dữ liệu).")

        self.n_features_in_ = X.shape[1]
        self.estimators_ = []

        if not disable_dm and sw is None:
            if np.isscalar(self.alpha):
                base_a = np.full(n, float(self.alpha))
            else:
                base_a = np.asarray(self.alpha, dtype=float)
                if base_a.shape[0] != n:
                    raise ValueError("alpha array must have length n_samples")
                if np.any(base_a <= 0):
                    raise ValueError("alpha must be > 0")

        if self.oob_score and not disable_dm and sw is None:
            oob_proba_sum = np.zeros((n, len(self.classes_)), dtype=float)
            oob_counts = np.zeros(n, dtype=int)

        for _ in range(self.n_estimators):
            if disable_dm:
                Xt, yt = X, y
                sw_tree = sw
            else:
                p = rng.dirichlet(base_a)
                counts = rng.multinomial(n, p).astype(float)
                Xt, yt = X, y
                sw_tree = counts

            base = self.base_estimator or DecisionTreeClassifier(
                max_depth=self.max_depth,
                random_state=rng.randint(0, 2**31 - 1),
            )
            est = clone(base)
            est.fit(Xt, yt, sample_weight=sw_tree)
            self.estimators_.append(est)

            if self.oob_score and not disable_dm and sw is None:
                oob_mask = (sw_tree == 0.0)
                if np.any(oob_mask):
                    proba_est = est.predict_proba(X)
                    proba_full = np.zeros((n, len(self.classes_)), dtype=float)
                    idx_map = np.searchsorted(self.classes_, est.classes_)
                    proba_full[:, idx_map] = proba_est
                    oob_proba_sum[oob_mask] += proba_full[oob_mask]
                    oob_counts[oob_mask] += 1

        if self.oob_score and not disable_dm and sw is None:
            has_oob = oob_counts > 0
            if not np.any(has_oob):
                raise ValueError("oob_score=True nhưng không có mẫu OOB nào; hãy tăng n_estimators.")
            oob_df = np.full((n, len(self.classes_)), np.nan, dtype=float)
            oob_df[has_oob] = oob_proba_sum[has_oob] / oob_counts[has_oob, None]
            self.oob_decision_function_ = oob_df
            y_pred_oob = np.full(n, -1, dtype=int)
            y_pred_oob[has_oob] = np.argmax(oob_df[has_oob], axis=1)
            y_true_idx = np.searchsorted(self.classes_, y)
            valid = has_oob
            self.oob_score_ = np.mean(y_pred_oob[valid] == y_true_idx[valid])

        return self

    def predict_proba(self, X):
        check_is_fitted(self, "estimators_")
        X = check_array(X)
        return sum(e.predict_proba(X) for e in self.estimators_) / len(self.estimators_)

    def predict(self, X):
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]

    @property
    def feature_importances_(self):
        arr = [getattr(e, "feature_importances_", np.zeros(self.n_features_in_))
               for e in self.estimators_]
        return np.mean(arr, axis=0)


# --------------------------- Regressor ---------------------------
class DirichletMultinomialBaggingRFRegressor(RegressorMixin, BaseEstimator):
    def __init__(self, n_estimators=100, alpha=1.0, base_estimator=None,
                 max_depth=None, random_state=None, oob_score=False):
        self.n_estimators = n_estimators
        self.alpha = alpha
        self.base_estimator = base_estimator
        self.max_depth = max_depth
        self.random_state = random_state
        self.oob_score = oob_score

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

        disable_dm = (sw is not None and _is_int_like_nonneg(sw)) or (sw is None and _has_duplicate_rows(X))
        if self.oob_score and disable_dm:
            raise ValueError("oob_score=True chỉ hỗ trợ khi dùng Dirichlet–Multinomial bagging (không dùng integer-like sample_weight và không pre-duplicate dữ liệu).")

        self.n_features_in_ = X.shape[1]
        self.estimators_ = []

        if not disable_dm and sw is None:
            if np.isscalar(self.alpha):
                base_a = np.full(n, float(self.alpha))
            else:
                base_a = np.asarray(self.alpha, dtype=float)
                if base_a.shape[0] != n:
                    raise ValueError("alpha array must have length n_samples")
                if np.any(base_a <= 0):
                    raise ValueError("alpha must be > 0")

        if self.oob_score and not disable_dm and sw is None:
            oob_sum = np.zeros(n, dtype=float)
            oob_counts = np.zeros(n, dtype=int)

        for _ in range(self.n_estimators):
            if disable_dm:
                Xt, yt = X, y
                sw_tree = sw
            else:
                p = rng.dirichlet(base_a)
                counts = rng.multinomial(n, p).astype(float)
                Xt, yt = X, y
                sw_tree = counts

            base = self.base_estimator or DecisionTreeRegressor(
                max_depth=self.max_depth,
                random_state=rng.randint(0, 2**31 - 1),
            )
            est = clone(base)
            est.fit(Xt, yt, sample_weight=sw_tree)
            self.estimators_.append(est)

            if self.oob_score and not disable_dm and sw is None:
                oob_mask = (sw_tree == 0.0)
                if np.any(oob_mask):
                    pred_est = est.predict(X)
                    oob_sum[oob_mask] += pred_est[oob_mask]
                    oob_counts[oob_mask] += 1

        if self.oob_score and not disable_dm and sw is None:
            has_oob = oob_counts > 0
            if not np.any(has_oob):
                raise ValueError("oob_score=True nhưng không có mẫu OOB nào; hãy tăng n_estimators.")
            oob_pred = np.full(n, np.nan, dtype=float)
            oob_pred[has_oob] = oob_sum[has_oob] / oob_counts[has_oob]
            self.oob_prediction_ = oob_pred
            self.oob_score_ = r2_score(y[has_oob], oob_pred[has_oob])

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
