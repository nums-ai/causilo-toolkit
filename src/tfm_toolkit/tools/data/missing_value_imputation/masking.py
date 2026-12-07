"""Train-only mixed-audit masks; targets must not be passed to this module."""
import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype, is_bool_dtype


class AuditMasker:
    """Fixed MCAR 10/30% or observed-feature MAR 30% on observed cells.

    MAR leaves the first usable numeric (or categorical fallback) predictor observed as an anchor. Its
    training mean/std/median and a training-calibrated logistic intercept are
    frozen. Probability increases with anchor value; the anchor itself is never
    synthetically masked. Native missing anchor values use its training median.
    Dataset eligibility and mask seeds must be declared before evaluation.
    """
    def __init__(self, pattern):
        if pattern not in ('mcar10', 'mcar30', 'mar30'):
            raise ValueError('Unknown mixed-audit mask pattern.')
        self.pattern = pattern
        self._state = None

    def fit(self, X_train):
        if not isinstance(X_train, pd.DataFrame) or not X_train.columns.is_unique or X_train.empty:
            raise ValueError('Expected nonempty training predictors with unique columns.')
        self._state = None
        anchor_state = None
        if self.pattern == 'mar30':
            for col in X_train:
                series = X_train[col]
                if is_numeric_dtype(series.dtype) and not is_bool_dtype(series.dtype):
                    values = series.dropna().to_numpy(dtype=float)
                    if len(values) and np.isfinite(values).all() and values.std() > 0:
                        anchor_state = (col, float(np.median(values)), float(values.mean()), float(values.std()), None)
                        break
            if anchor_state is None:
                for col in X_train:
                    series = X_train[col].dropna()
                    if series.nunique() > 1:
                        # Nominal categories have no inherent numeric order. Freeze
                        # first-observed training order as this audit's operating point.
                        mapping = {value: float(i) for i, value in enumerate(pd.unique(series))}
                        scores = series.map(mapping).to_numpy(dtype=float)
                        anchor_state = (col, float(np.median(scores)), float(scores.mean()),
                                        float(scores.std()), mapping)
                        break
            if anchor_state is None:
                raise ValueError('MAR requires a nonconstant observed anchor predictor.')
            col, median, mean, std, mapping = anchor_state
            observed = X_train.notna().to_numpy()
            eligible = observed.copy()
            eligible[:, X_train.columns.get_loc(col)] = False
            if not eligible.any() or .3 * observed.sum() >= eligible.sum():
                raise ValueError('Too few cells outside the observed MAR anchor for 30% missingness.')
            scores = X_train[col].map(mapping).astype(float) if mapping is not None else X_train[col]
            z = (scores.fillna(median).to_numpy(dtype=float) - mean) / std
            weights = eligible.sum(axis=1)
            # Calibrate expected fraction of all initially observed training cells.
            low, high = -50., 50.
            for _ in range(80):
                mid = (low + high) / 2
                expected = np.dot(self._sigmoid(z + mid), weights) / observed.sum()
                if expected < .3:
                    low = mid
                else:
                    high = mid
            anchor_state = (*anchor_state, (low + high) / 2)
        self._state = (X_train.columns.copy(), anchor_state)
        return self

    @staticmethod
    def _sigmoid(values):
        return 1 / (1 + np.exp(-np.clip(values, -50, 50)))

    def mask(self, X, *, seed):
        if self._state is None:
            raise ValueError('Fit the mask on training predictors first.')
        columns, anchor = self._state
        if not isinstance(X, pd.DataFrame) or not X.columns.equals(columns):
            raise ValueError('Query predictor schema must match training.')
        eligible = X.notna().to_numpy()
        if anchor is None:
            probability = .1 if self.pattern == 'mcar10' else .3
        else:
            col, median, mean, std, mapping, intercept = anchor
            eligible[:, columns.get_loc(col)] = False
            scores = X[col].map(mapping).astype(float) if mapping is not None else X[col]
            values = scores.fillna(median).to_numpy(dtype=float)
            if not np.isfinite(values).all():
                raise ValueError('MAR query anchor must be finite.')
            probability = self._sigmoid((values - mean) / std + intercept)[:, None]
        selected = (np.random.default_rng(seed).random(X.shape) < probability) & eligible
        return pd.DataFrame(selected, index=X.index, columns=X.columns)
