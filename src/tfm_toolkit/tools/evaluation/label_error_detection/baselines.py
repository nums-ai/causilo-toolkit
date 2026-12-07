"""Pinned independent benchmark estimator; not a TFM prediction backend."""
from importlib.metadata import version
from numbers import Integral

import numpy as np
import pandas as pd


class CatBoostProbabilityEstimator:
    """Fresh CPU CatBoost 1.2.8 with fixed training-only schema preparation."""

    def __init__(self, *, seed: int, cpus: int, iterations: int = 300):
        if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
            raise ValueError('seed must be a nonnegative integer.')
        for name, value in (('cpus', cpus), ('iterations', iterations)):
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
                raise ValueError(f'{name} must be a positive integer.')
        self.seed, self.cpus, self.iterations = seed, int(cpus), int(iterations)

    def fit(self, X: pd.DataFrame, y: pd.Series):
        if version('catboost') != '1.2.8':
            raise RuntimeError('The frozen independent baseline requires catboost==1.2.8.')
        from catboost import CatBoostClassifier
        if X.empty or not X.columns.is_unique or not X.index.equals(y.index) or y.isna().any():
            raise ValueError('CatBoost context needs aligned nonempty features and labels.')
        self.columns_ = X.columns.copy()
        self.categorical_ = [c for c in X if not pd.api.types.is_numeric_dtype(X[c].dtype)]
        self.model_ = CatBoostClassifier(
            iterations=self.iterations, depth=6, learning_rate=.05,
            loss_function='MultiClass' if y.nunique() > 2 else 'Logloss',
            random_seed=self.seed, thread_count=self.cpus, task_type='CPU',
            verbose=False, allow_writing_files=False, cat_features=self.categorical_,
        )
        self.model_.fit(self._prepare(X), y.to_numpy())
        self.classes_ = np.asarray(self.model_.classes_)
        return self

    def _prepare(self, X):
        if not X.columns.is_unique or set(X.columns) != set(self.columns_):
            raise ValueError('CatBoost query feature schema must match training context.')
        values = X.reindex(columns=self.columns_).copy()
        for column in self.columns_:
            if column in self.categorical_:
                values[column] = values[column].astype('string').fillna('__tfm_missing__').astype(str)
            else:
                values[column] = pd.to_numeric(values[column], errors='raise').to_numpy(dtype=float, na_value=np.nan)
        return values

    def predict_proba(self, X):
        if not hasattr(self, 'model_'):
            raise ValueError('Fit the CatBoost context first.')
        return pd.DataFrame(self.model_.predict_proba(self._prepare(X)),
                            index=X.index, columns=self.classes_)
