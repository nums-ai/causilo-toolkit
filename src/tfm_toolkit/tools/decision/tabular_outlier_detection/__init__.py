"""Label-free conditional residual anomaly scoring."""

from collections.abc import Callable

import numpy as np
import pandas as pd

from tfm_toolkit import Predictor
from tfm_toolkit.backends import Backend


class ResidualOutlierDetector:
    """Predict each selected numeric column from the other columns.

    No anomaly labels are accepted. Larger scores indicate less predictable
    rows. The backend factory must return a fresh regression backend per target.
    Train medians impute missing values; train interquartile scales normalize
    residuals. Constant columns use their constant prediction. All input columns
    remain available as predictors, even with a target-column budget.
    """

    def __init__(self, backend_factory: Callable[[], Backend], *, reuse: bool = True,
                 max_targets: int | None = None, seed: int = 1) -> None:
        if max_targets is not None and (isinstance(max_targets, bool) or not isinstance(max_targets, int) or max_targets < 1):
            raise ValueError("max_targets must be a positive integer or None.")
        self.backend_factory = backend_factory
        self.reuse = reuse
        self.max_targets = max_targets
        self.seed = seed
        self._train = None

    @staticmethod
    def _numeric(X: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame) or not X.columns.is_unique:
            raise ValueError("X must be a DataFrame with unique feature columns.")
        if X.shape[1] < 2 or not all(pd.api.types.is_numeric_dtype(d) for d in X.dtypes):
            raise ValueError("At least two numeric feature columns are required.")
        values = X.astype(float)
        if np.isinf(values.to_numpy()).any():
            raise ValueError("Infinite feature values are unsupported.")
        return values

    def fit(self, X_train: pd.DataFrame) -> "ResidualOutlierDetector":
        """Prepare fixed train context without receiving anomaly labels."""
        self._train = None  # failed refits must not expose stale fitted state
        self._predictors, self._constants = {}, {}
        X = self._numeric(X_train)
        if len(X) < 2:
            raise ValueError("At least two train rows are required.")
        medians = X.median()
        if medians.isna().any():
            raise ValueError("Every train column must contain a finite value.")
        X = X.fillna(medians).copy()
        scales = X.quantile(.75) - X.quantile(.25)
        scales = scales.where(scales > 0, X.std(ddof=0)).where(lambda s: s > 0, 1.)
        positions = np.arange(X.shape[1])
        if self.max_targets is not None and self.max_targets < len(positions):
            positions = np.sort(np.random.default_rng(self.seed).choice(
                positions, self.max_targets, replace=False))
        targets = tuple(X.columns[positions])
        predictors = {}
        constants = {}
        for target in targets:
            if X[target].nunique() == 1:
                constants[target] = float(X[target].iloc[0])
            elif self.reuse:
                predictors[target] = self._prepare(X, target)
        self._medians, self._scales = medians, scales
        self.targets_, self._predictors, self._constants = targets, predictors, constants
        self._train = X
        return self

    def _prepare(self, X: pd.DataFrame, target) -> Predictor:
        return Predictor(backend=self.backend_factory()).fit(
            X.drop(columns=[target]), X[target])

    def score_samples(self, X_query: pd.DataFrame) -> pd.Series:
        """Return mean absolute scaled residuals in query order, including duplicates."""
        if self._train is None:
            raise ValueError("Call fit before score_samples.")
        X = self._numeric(X_query)
        if set(X.columns) != set(self._train.columns):
            raise ValueError("Query columns must match train columns exactly.")
        X = X.reindex(columns=self._train.columns).fillna(self._medians)
        scores = np.zeros(len(X), dtype=float)
        if not len(X):
            return pd.Series(scores, index=X.index, name="outlier_score")
        for target in self.targets_:
            if target in self._constants:
                prediction = self._constants[target]
            else:
                predictor = self._predictors.get(target)
                if predictor is None:
                    predictor = self._prepare(self._train, target)
                prediction = predictor.predict(X.drop(columns=[target])).to_numpy(dtype=float)
                if not np.isfinite(prediction).all():
                    raise ValueError("Backend returned nonfinite predictions.")
            scores += np.abs(X[target].to_numpy() - prediction) / self._scales[target]
        return pd.Series(scores / len(self.targets_), index=X.index, name="outlier_score")


__all__ = ["ResidualOutlierDetector"]
