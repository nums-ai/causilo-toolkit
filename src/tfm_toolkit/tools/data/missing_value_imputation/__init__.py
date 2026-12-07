"""Train-fitted supervised imputation through the shared Predictor API."""
from collections.abc import Callable, Mapping
from numbers import Integral
import json

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype

from tfm_toolkit import Predictor

__all__ = ["MissingValueImputer"]


class MissingValueImputer:
    """Fit a predictor per column using only observed training labels.

    predictor_factory(task) must return a fresh Predictor for classification or
    regression. Column order and iteration count fix the chained update order.
    Transform replays frozen training stages; query rows never become context.
    By default, predictors are reconstructed one stage at a time from frozen
    training cells and saved updates, bounding model residency. Enable
    cache_predictors only when all stage models fit in memory.
    Entirely unobserved training columns fail unless the caller declares an
    explicit prior in empty_column_values; such columns receive no fabricated
    training labels or supervised fit.
    """

    def __init__(self, predictor_factory: Callable[[str], Predictor], *, n_iter: int = 1,
                 cache_predictors: bool = False, empty_column_values: Mapping | None = None):
        if isinstance(n_iter, bool) or not isinstance(n_iter, Integral) or n_iter < 1:
            raise ValueError("n_iter must be a positive integer.")
        if not isinstance(cache_predictors, bool):
            raise ValueError('cache_predictors must be boolean.')
        if empty_column_values is not None and not isinstance(empty_column_values, Mapping):
            raise ValueError('empty_column_values must map column names to explicit prior values.')
        self.empty_column_values = dict(empty_column_values or {})
        self.cache_predictors = cache_predictors
        self.predictor_factory = predictor_factory
        self.n_iter = int(n_iter)
        self._state = None

    @staticmethod
    def _validate(X):
        if not isinstance(X, pd.DataFrame) or X.shape[1] == 0 or not X.columns.is_unique:
            raise ValueError("Expected a DataFrame with unique feature columns.")

    def fit(self, X_train: pd.DataFrame):
        """Prepare reusable stages without accessing held-out rows or targets."""
        self._state = None
        self.provenance_ = []
        self.fallback_columns_ = []
        self._validate(X_train)
        if len(X_train) == 0:
            raise ValueError("Training rows are required.")
        if set(self.empty_column_values) - set(X_train.columns):
            raise ValueError('Empty-column priors contain an unknown feature name.')
        numeric, defaults, domains = {}, {}, {}
        for col in X_train:
            observed = X_train[col].dropna()
            numeric[col] = is_numeric_dtype(X_train[col].dtype) and not is_bool_dtype(X_train[col].dtype)
            if observed.empty:
                if col not in self.empty_column_values:
                    raise ValueError(f"Column {col!r} has no observed training values.")
                prior = self.empty_column_values[col]
                if np.ndim(prior) != 0 or pd.isna(prior):
                    raise ValueError('Empty-column priors must be nonmissing scalar values.')
                if numeric[col]:
                    if np.iscomplexobj(prior) or not np.isfinite(float(prior)):
                        raise ValueError('Numeric empty-column priors must be finite real values.')
                    defaults[col] = float(prior)
                else:
                    hash(prior)
                    dtype = X_train[col].dtype
                    if isinstance(dtype, pd.CategoricalDtype) and prior not in dtype.categories:
                        raise ValueError('Empty-column categorical prior must belong to the declared domain.')
                    defaults[col], domains[col] = prior, (prior,)
                self.fallback_columns_.append(col)
                continue
            if numeric[col]:
                if np.iscomplexobj(observed.to_numpy()) or not np.isfinite(observed.to_numpy(dtype=float)).all():
                    raise ValueError("Numeric training values must be finite real numbers.")
                defaults[col] = float(observed.median())
            else:
                domains[col] = tuple(pd.unique(observed))
                defaults[col] = observed.value_counts(sort=False).idxmax()
        state = (X_train.columns.copy(), numeric, defaults, domains, [], X_train.copy(deep=True))
        filled = self._initialize(X_train, state)
        missing = X_train.isna()
        stages = state[4]
        for _ in range(self.n_iter):
            for col in X_train:
                observed = ~missing[col].to_numpy()
                features = X_train.columns.drop(col)
                labels = X_train[col].iloc[np.flatnonzero(observed)].copy()
                # Single-valued labels need no model (also handles one-column tables).
                model = None
                constant = defaults[col]
                needs_model = bool(len(features) and labels.nunique() > 1)
                if needs_model and (self.cache_predictors or missing[col].any()):
                    task = "regression" if numeric[col] else "classification"
                    model = self.predictor_factory(task)
                    model.fit(filled.loc[:, features].iloc[np.flatnonzero(observed)], labels)
                    self._record_provenance(model)
                self._apply(filled, missing, (col, features, model, constant), state)
                updates = filled[col].iloc[np.flatnonzero(missing[col].to_numpy())].to_numpy(copy=True)
                stages.append((col, features, model if self.cache_predictors else None,
                               constant, needs_model, updates))
                del model
        self._state = (*state, self._restore_types(filled, X_train, state))
        return self

    def _initialize(self, X, state):
        columns, numeric, defaults, domains = state[:4]
        if not X.columns.equals(columns):
            raise ValueError("Transform columns must match training columns in order.")
        result = X.copy(deep=True)
        for col in columns:
            observed = X[col].dropna()
            if numeric[col]:
                if not is_numeric_dtype(X[col].dtype) or is_bool_dtype(X[col].dtype):
                    raise ValueError(f"Column {col!r} must be numeric.")
                if not np.isfinite(observed.to_numpy(dtype=float)).all():
                    raise ValueError("Numeric query values must be finite.")
                if X[col].isna().any():
                    converted = X[col].astype(float)
                    if any(a != b for a, b in zip(observed, converted[X[col].notna()])):
                        raise ValueError("Numeric conversion would change observed values.")
                    result[col] = converted.fillna(defaults[col])
            else:
                # Object permits filling categorical/boolean/string columns while
                # preserving the original scalar values and categorical domain.
                result[col] = X[col].astype(object).where(X[col].notna(), defaults[col])
        return result

    @staticmethod
    def _apply(filled, missing, stage, state):
        col, features, model, constant = stage
        rows = np.flatnonzero(missing[col].to_numpy())
        if not len(rows):
            return
        values = (pd.Series(constant, index=filled.index[rows]) if model is None
                  else model.predict(filled.loc[:, features].iloc[rows]))
        if values.isna().any():
            raise ValueError(f"Predictor returned missing values for {col!r}.")
        if state[1][col]:
            if not np.isfinite(values.to_numpy(dtype=float)).all():
                raise ValueError("Predictor returned nonfinite numeric values.")
        elif not values.isin(state[3][col]).all():
            raise ValueError(f"Predictor returned values outside the training domain for {col!r}.")
        filled.iloc[rows, filled.columns.get_loc(col)] = values.to_numpy()

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Replay training state and fill missing cells without fitting query rows."""
        if self._state is None:
            raise ValueError("Call fit before transform.")
        self._validate(X)
        filled = self._initialize(X, self._state)
        missing = X.isna()
        training = self._state[5]
        train_missing = training.isna()
        train_filled = self._initialize(training, self._state)
        for col, features, cached, constant, needs_model, updates in self._state[4]:
            if missing[col].any():
                model = cached
                if needs_model and model is None:
                    observed_rows = np.flatnonzero(~train_missing[col].to_numpy())
                    task = 'regression' if self._state[1][col] else 'classification'
                    model = self.predictor_factory(task)
                    model.fit(train_filled.loc[:, features].iloc[observed_rows],
                              training[col].iloc[observed_rows])
                    self._record_provenance(model)
                self._apply(filled, missing, (col, features, model, constant), self._state)
                del model
            rows = np.flatnonzero(train_missing[col].to_numpy())
            if len(rows):
                train_filled.iloc[rows, train_filled.columns.get_loc(col)] = updates
        return self._restore_types(filled, X, self._state)

    def _record_provenance(self, predictor):
        value = getattr(predictor.backend, 'provenance_', None)
        if value is not None:
            identity = json.dumps(value, sort_keys=True)
            if all(json.dumps(item, sort_keys=True) != identity for item in self.provenance_):
                self.provenance_.append(value)

    @staticmethod
    def _restore_types(filled, X, state):
        for col in X:
            if not state[1][col]:
                dtype = X[col].dtype
                if isinstance(dtype, pd.CategoricalDtype):
                    additional = [v for v in state[3][col] if v not in dtype.categories]
                    if additional:
                        dtype = pd.CategoricalDtype(list(dtype.categories) + additional, ordered=dtype.ordered)
                filled[col] = filled[col].astype(dtype)
        return filled

    def fit_transform(self, X_train: pd.DataFrame) -> pd.DataFrame:
        self.fit(X_train)
        return self._state[6].copy(deep=True)
