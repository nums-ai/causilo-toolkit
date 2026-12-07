"""Train-fitted supervised imputation through the shared Predictor API."""
from collections.abc import Callable
from numbers import Integral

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
    Entirely unobserved training columns are unsupported and fail explicitly.
    """

    def __init__(self, predictor_factory: Callable[[str], Predictor], *, n_iter: int = 1):
        if isinstance(n_iter, bool) or not isinstance(n_iter, Integral) or n_iter < 1:
            raise ValueError("n_iter must be a positive integer.")
        self.predictor_factory = predictor_factory
        self.n_iter = int(n_iter)
        self._state = None

    @staticmethod
    def _validate(X):
        if not isinstance(X, pd.DataFrame) or X.shape[1] == 0 or not X.columns.is_unique:
            raise ValueError("Expected a DataFrame with unique feature columns.")

    def fit(self, X_train: pd.DataFrame):
        """Prepare reusable stages without accessing held-out rows or targets."""
        self._validate(X_train)
        if len(X_train) == 0:
            raise ValueError("Training rows are required.")
        numeric, defaults, domains = {}, {}, {}
        for col in X_train:
            observed = X_train[col].dropna()
            if observed.empty:
                raise ValueError(f"Column {col!r} has no observed training values.")
            numeric[col] = is_numeric_dtype(observed.dtype) and not is_bool_dtype(observed.dtype)
            if numeric[col]:
                if np.iscomplexobj(observed.to_numpy()) or not np.isfinite(observed.to_numpy(dtype=float)).all():
                    raise ValueError("Numeric training values must be finite real numbers.")
                defaults[col] = float(observed.median())
            else:
                domains[col] = tuple(pd.unique(observed))
                defaults[col] = observed.value_counts(sort=False).idxmax()
        state = (X_train.columns.copy(), numeric, defaults, domains, [])
        filled = self._initialize(X_train, state)
        missing = X_train.isna()
        stages = state[-1]
        for _ in range(self.n_iter):
            for col in X_train:
                observed = ~missing[col].to_numpy()
                features = X_train.columns.drop(col)
                labels = X_train[col].iloc[np.flatnonzero(observed)].copy()
                # Single-valued labels need no model (also handles one-column tables).
                model = None
                constant = defaults[col]
                if len(features) and labels.nunique() > 1:
                    task = "regression" if numeric[col] else "classification"
                    model = self.predictor_factory(task)
                    model.fit(filled.loc[:, features].iloc[np.flatnonzero(observed)], labels)
                stages.append((col, features, model, constant))
                self._apply(filled, missing, stages[-1], state)
        self._state = state
        return self

    def _initialize(self, X, state):
        columns, numeric, defaults, domains, _ = state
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
        """Fill missing cells, preserving observed cells, index and row order."""
        if self._state is None:
            raise ValueError("Call fit before transform.")
        self._validate(X)
        filled = self._initialize(X, self._state)
        missing = X.isna()
        for stage in self._state[-1]:
            self._apply(filled, missing, stage, self._state)
        for col in X:
            if not self._state[1][col]:
                dtype = X[col].dtype
                if isinstance(dtype, pd.CategoricalDtype):
                    additional = [v for v in self._state[3][col] if v not in dtype.categories]
                    if additional:
                        dtype = pd.CategoricalDtype(list(dtype.categories) + additional, ordered=dtype.ordered)
                filled[col] = filled[col].astype(dtype)
        return filled

    def fit_transform(self, X_train: pd.DataFrame) -> pd.DataFrame:
        return self.fit(X_train).transform(X_train)
