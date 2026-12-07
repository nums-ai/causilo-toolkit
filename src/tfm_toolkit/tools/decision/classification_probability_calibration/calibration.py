"""Independent beta/Dirichlet fitting and cross-fitted probability blending.

Provider inference belongs in backend adapters. This module consumes probabilities
and never fits, refits, or changes a provider's model.
"""
from collections.abc import Iterable

import numpy as np
import pandas as pd

EPSILON = 1e-12
PROBABILITY_SUM_TOLERANCE = 1e-6
METHODS = ("raw", "sigmoid", "isotonic", "temperature", "beta", "dirichlet",
           "conventional_policy", "blend")


def probabilities(frame, classes=None):
    if not isinstance(frame, pd.DataFrame) or not frame.columns.is_unique:
        raise ValueError("Probabilities must be a DataFrame with unique class columns.")
    if len(frame.columns) < 2 or frame.columns.hasnans:
        raise ValueError("At least two non-missing class columns are required.")
    if classes is not None:
        if set(frame.columns) != set(classes):
            raise ValueError("Prediction class columns must match fitted classes exactly.")
        frame = frame.reindex(columns=classes)
    values = frame.to_numpy(dtype=float)
    if (not np.isfinite(values).all() or (values < 0).any() or (values > 1).any()
            or not np.allclose(values.sum(axis=1), 1, atol=PROBABILITY_SUM_TOLERANCE, rtol=0)):
        raise ValueError("Probabilities must be finite, in [0, 1], and sum to one.")
    # Canonicalize harmless FP32 row-sum error once, in float64, for every
    # candidate and the raw comparator. Do not repair genuinely invalid rows.
    return values / values.sum(axis=1, keepdims=True)


def safe(values):
    values = np.clip(values, EPSILON, 1)
    return values / values.sum(axis=1, keepdims=True)


def loss(p, y):
    return float(-np.log(safe(p)[np.arange(len(y)), y]).mean())


def _fit_mapping(method, p, y):
    if method == "raw":
        return lambda q: q.copy()
    from scipy.optimize import minimize
    from scipy.special import expit, softmax

    k = p.shape[1]
    if method in ("sigmoid", "isotonic", "temperature"):
        # FrozenEstimator prevents even an accidental model refit. Integer class
        # encoding fixes sklearn's sorted-label order to our declared columns.
        from sklearn.base import BaseEstimator, ClassifierMixin
        from sklearn.calibration import CalibratedClassifierCV
        from sklearn.frozen import FrozenEstimator

        class SavedProbabilities(ClassifierMixin, BaseEstimator):
            def __init__(self, n_classes):
                self.n_classes = n_classes
                self.classes_ = np.arange(n_classes)

            def fit(self, X, y):
                raise RuntimeError("A saved-probability estimator must never be refit.")

            def predict_proba(self, X):
                return X

            def predict(self, X):
                return np.asarray(X).argmax(axis=1)

            def __sklearn_is_fitted__(self):
                return True

        # sklearn 1.9.1 still routes FrozenEstimator through cross_val_predict.
        # Its default five-fold splitter would reject supported small classes.
        # One explicit prefit partition scores every calibration row, while the
        # empty training side and FrozenEstimator prohibit any base-model fit.
        prefit = [(np.empty(0, dtype=int), np.arange(len(y)))]
        estimator = CalibratedClassifierCV(
            FrozenEstimator(SavedProbabilities(k)), method=method, cv=prefit, n_jobs=1)
        estimator.fit(safe(p), y)
        return lambda q: safe(estimator.predict_proba(safe(q)))
    if method == "beta":
        if k != 2:
            raise ValueError("Beta calibration applies only to binary probabilities.")
        def features(q):
            q = safe(q)[:, 1]
            return np.column_stack((np.log(q), -np.log1p(-q), np.ones(len(q))))
        x = features(p)
        def objective(w):
            z = x @ w
            return np.logaddexp(0, z).mean() - (y * z).mean()
        fit = minimize(objective, [1., 1., 0.], method="L-BFGS-B",
                       bounds=[(0, None), (0, None), (None, None)])
        if not fit.success:
            raise RuntimeError(f"Beta optimization failed: {fit.message}")
        def apply(q):
            out = expit(features(q) @ fit.x)
            return safe(np.column_stack((1 - out, out)))
        return apply
    if method == "dirichlet":
        # Identity-centred L2 penalty: lambda=1, objective is average NLL.
        # This is independently implemented, not companion-code reuse.
        x = np.log(safe(p))
        identity = np.eye(k)
        def unpack(w):
            return w[:k*k].reshape(k, k), w[k*k:]
        def objective(w):
            matrix, bias = unpack(w)
            out = softmax(x @ matrix + bias, axis=1)
            residual = out.copy()
            residual[np.arange(len(y)), y] -= 1
            residual /= len(y)
            value = loss(out, y) + .5 * (((matrix - identity)**2).sum() + (bias**2).sum())
            gradient = np.r_[(x.T @ residual + matrix - identity).ravel(),
                             residual.sum(axis=0) + bias]
            return value, gradient
        fit = minimize(objective, np.r_[identity.ravel(), np.zeros(k)],
                       jac=True, method="L-BFGS-B")
        if not fit.success:
            raise RuntimeError(f"Dirichlet optimization failed: {fit.message}")
        matrix, bias = unpack(fit.x)
        return lambda q: safe(softmax(np.log(safe(q)) @ matrix + bias, axis=1))
    raise ValueError(f"Unknown mapping {method!r}.")


class ProbabilityCalibrator:
    """Fit a probability mapping on labels disjoint from model-fitting rows.

    Columns declare class identity and order; row index declares stable dataset
    identity, not a reset positional index. At least three examples per declared
    class are required. Low support falls back to raw, retaining every column.
    ``blend`` fits a regularized simplex ensemble from three-fold out-of-fold
    predictions. ``conventional_policy`` selects the lowest OOF log loss.
    Test labels are never accepted by this API.
    """
    def __init__(self, method="blend", *, seed=19):
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}")
        self.method = method
        self.seed = seed

    def fit(self, calibration_probabilities: pd.DataFrame, y_calibration: pd.Series,
            *, model_fit_ids: Iterable, regime="iid", cv_splits=None):
        if regime not in ("iid", "grouped", "temporal"):
            raise ValueError("regime must be iid, grouped or temporal.")
        p = probabilities(calibration_probabilities)
        index = calibration_probabilities.index
        if not index.is_unique or index.hasnans or not len(index):
            raise ValueError("Calibration row index must be nonempty, unique, non-missing.")
        fit_index = pd.Index(list(model_fit_ids))
        if not len(fit_index) or not fit_index.is_unique or fit_index.hasnans:
            raise ValueError("model_fit_ids must be nonempty, unique, non-missing.")
        if len(index.intersection(fit_index)):
            raise ValueError("Model fit and calibration rows must be disjoint.")
        if not isinstance(y_calibration, pd.Series) or not y_calibration.index.equals(index):
            raise ValueError("Calibration labels must have the same index as probabilities.")
        classes = calibration_probabilities.columns.copy()
        if y_calibration.isna().any() or not y_calibration.isin(classes).all():
            raise ValueError("Every label must belong to the declared class columns.")
        y = classes.get_indexer(y_calibration)
        counts = np.bincount(y, minlength=len(classes))
        fallback = None
        details = {}
        if counts.min() < 3:
            fallback = "insufficient_class_support"
            mapping = _fit_mapping("raw", p, y)
        elif (self.method in ("blend", "conventional_policy")
              and regime != "iid" and cv_splits is None):
            fallback = "selection_folds_unavailable"
            mapping = _fit_mapping("raw", p, y)
        elif self.method in ("blend", "conventional_policy"):
            from sklearn.model_selection import StratifiedKFold
            from scipy.optimize import minimize
            candidates = ["raw", "sigmoid", "isotonic", "temperature",
                          "beta" if len(classes) == 2 else "dirichlet"]
            oof = np.full((len(p), len(candidates), len(classes)), np.nan)
            folds = list(StratifiedKFold(3, shuffle=True, random_state=self.seed).split(p, y)
                         if cv_splits is None else cv_splits)
            seen = set()
            if not folds:
                raise ValueError("cv_splits must contain at least one fold.")
            for train, valid in folds:
                train, valid = np.asarray(train), np.asarray(valid)
                for rows in (train, valid):
                    if (rows.ndim != 1 or not len(rows) or rows.dtype.kind not in "iu"
                            or len(np.unique(rows)) != len(rows)
                            or rows.min() < 0 or rows.max() >= len(p)):
                        raise ValueError("cv_splits indices must be unique bounded integer positions.")
                if set(train) & set(valid) or seen & set(valid):
                    raise ValueError("cv_splits train/valid must be disjoint with unique validation rows.")
                if np.bincount(y[train], minlength=len(classes)).min() < 2:
                    raise ValueError("cv_splits training needs at least two labels per class.")
                seen.update(valid)
                for j, method in enumerate(candidates):
                    oof[valid, j] = _fit_mapping(method, p[train], y[train])(p[valid])
            observed = np.array(sorted(seen))
            oof, selection_y = oof[observed], y[observed]
            scores = np.array([loss(oof[:, j], selection_y) for j in range(len(candidates))])
            weights = np.zeros(len(candidates))
            if self.method == "conventional_policy":
                weights[scores.argmin()] = 1
                if weights[0] == 1:
                    fallback = "cross_validation_favors_raw"
            else:
                # Frozen raw-centred regularization; no test-informed tuning.
                prior = np.zeros(len(candidates))
                prior[0] = 1
                def objective(w):
                    return loss(np.einsum("nmk,m->nk", oof, w), selection_y) + .02 * ((w-prior)**2).sum()
                fit = minimize(objective, prior, method="SLSQP",
                               bounds=[(0, 1)] * len(candidates),
                               constraints={"type": "eq", "fun": lambda w: w.sum()-1},
                               options={"ftol": 1e-10, "maxiter": 200})
                if not fit.success:
                    raise RuntimeError(f"Blend optimization failed: {fit.message}")
                weights = np.maximum(fit.x, 0)
                weights /= weights.sum()
                if objective(weights) >= scores[0]:
                    weights = prior
                    fallback = "cross_validation_favors_raw"
            mappings = [_fit_mapping(m, p, y) for m in candidates]
            def mapping(q):
                if weights[0] == 1:
                    return q.copy()
                return safe(sum(w * m(q) for w, m in zip(weights, mappings)))
            details = {"candidates": candidates, "oof_log_loss": scores.tolist(),
                       "weights": weights.tolist(), "folds": len(folds),
                       "selection_rows": len(observed)}
        else:
            mapping = _fit_mapping(self.method, p, y)
        # Publish state atomically after all checks/optimizations succeed.
        self.classes_ = classes
        self.calibration_ids_ = index.copy()
        self.model_fit_ids_ = fit_index.copy()
        self.class_support_ = counts
        self.n_calibration_labels_ = len(y)
        self.fallback_reason_ = fallback
        self.selection_ = details
        self._mapping = mapping
        return self

    def transform(self, query_probabilities: pd.DataFrame) -> pd.DataFrame:
        if not hasattr(self, "_mapping"):
            raise ValueError("Call fit before transform.")
        q = probabilities(query_probabilities, self.classes_)
        result = self._mapping(q) if len(q) else q
        return pd.DataFrame(result, index=query_probabilities.index, columns=self.classes_)


class CalibratedPredictor:
    """Wrap an already prepared probability provider without changing its fit.

    The provider's predict_proba(X), or a prepared callable(X), must return a
    DataFrame with class columns and exactly X.index. Pass actual training IDs.
    """
    def __init__(self, predictor, *, model_fit_ids, method="blend", seed=19):
        self.predictor = predictor
        self.model_fit_ids = tuple(model_fit_ids)
        self.calibrator = ProbabilityCalibrator(method, seed=seed)

    def _predict(self, X):
        predict = getattr(self.predictor, "predict_proba", None)
        if predict is None and callable(self.predictor):
            predict = self.predictor
        if not callable(predict):
            raise ValueError("Provider must expose predict_proba or be a prepared probability callable.")
        p = predict(X)
        if not isinstance(p, pd.DataFrame) or not p.index.equals(X.index):
            raise ValueError("Provider probabilities must retain the query index.")
        return p

    def fit(self, X_calibration, y_calibration, *, regime="iid", cv_splits=None):
        # Reject overlap before invoking a provider (which might be hosted).
        if len(X_calibration.index.intersection(pd.Index(self.model_fit_ids))):
            raise ValueError("Model fit and calibration rows must be disjoint.")
        if (not isinstance(y_calibration, pd.Series)
                or not y_calibration.index.equals(X_calibration.index)):
            raise ValueError("Calibration labels must have the same index as calibration rows.")
        self.calibrator.fit(self._predict(X_calibration), y_calibration,
                            model_fit_ids=self.model_fit_ids, regime=regime,
                            cv_splits=cv_splits)
        return self

    def predict_proba(self, X_query):
        return self.calibrator.transform(self._predict(X_query))
