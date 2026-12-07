"""Fixed central quantile bands, calibrated without changing the fitted model.

Independent implementation of nested split conformal (Gupta et al., 2022,
https://arxiv.org/abs/1910.10562), with a fixed finite quantile grid.
"""

from collections.abc import Callable
import math
from numbers import Real

import numpy as np
import pandas as pd


class NestedQuantileIntervals:
    """Select a central native quantile band using held-out calibration rows.

    ``quantiles_callback(X, levels)`` returns a numeric DataFrame with exactly
    those probability columns, in order, and exactly X's index (duplicates
    allowed). Calibration requests .001 through .999 once. Prediction requests
    only the selected pair, or .5 once for a zero-radius band.

    The caller must freeze the model, proper-training context, preprocessing
    and randomness, excluding calibration labels. Its full quantile family must
    be monotone and coherent across quantile requests, batches and calls: a
    two-level request must reproduce the same values as the full-grid request.
    Calibration checks observed full grids; serving cannot verify this global
    backend contract from a pair of quantiles.

    Under IID/exchangeable calibration and future scores, the extended nested
    split conformal construction gives marginal coverage at least ``coverage``.
    It gives no slice, temporal-shift or group-shift guarantee. Discrete scores
    can tie and overcover. The sentinel band is the whole real line; this API
    explicitly rejects if that band or an unsupported rank is selected, rather
    than returning clipped bounds. Coverage conditional on successful finite
    returns is not guaranteed. No efficiency or production-readiness claim is
    made.
    """

    def __init__(self, quantiles_callback: Callable, *, coverage=0.9):
        if not callable(quantiles_callback):
            raise ValueError("quantiles_callback must be callable.")
        if (isinstance(coverage, (bool, np.bool_)) or not isinstance(coverage, Real)
                or not math.isfinite(coverage) or not 0 < coverage < 1):
            raise ValueError("coverage must be finite and between zero and one.")
        self.quantiles_callback = quantiles_callback
        self.coverage = float(coverage)
        self._reset()

    def _reset(self):
        self._selected_k = None
        self.calibration_size_ = None
        self.calibration_rank_ = None

    @property
    def selected_k_(self):
        """Selected integer radius, or None before successful calibration."""
        return self._selected_k

    def _quantiles(self, X, levels):
        if not isinstance(X, pd.DataFrame):
            raise ValueError("Rows must be a DataFrame.")
        frame = self.quantiles_callback(X, list(levels))
        if not isinstance(frame, pd.DataFrame) or not frame.index.equals(X.index):
            raise ValueError("Quantiles must be a DataFrame aligned with rows.")
        if (len(frame.columns) != len(levels)
                or any(isinstance(p, (bool, np.bool_)) or not isinstance(p, Real)
                       for p in frame.columns)
                or list(frame.columns) != list(levels)):
            raise ValueError("Quantile columns must exactly match requested probabilities in order.")
        if any(not pd.api.types.is_numeric_dtype(dtype)
               or pd.api.types.is_bool_dtype(dtype)
               or pd.api.types.is_complex_dtype(dtype) for dtype in frame.dtypes):
            raise ValueError("Quantiles must be finite real numeric values.")
        values = frame.to_numpy(dtype=float, na_value=np.nan)
        if not np.isfinite(values).all():
            raise ValueError("Quantiles must be finite real numeric values.")
        if np.any(values[:, 1:] < values[:, :-1]):
            raise ValueError("Native quantile grid must be monotone; quantiles cross.")
        return values

    def calibrate(self, X_calibration, y_calibration):
        """Select the finite-sample order statistic; failed refits clear state."""
        self._reset()
        if (not isinstance(X_calibration, pd.DataFrame)
                or not isinstance(y_calibration, pd.Series)
                or not y_calibration.index.equals(X_calibration.index)):
            raise ValueError("Calibration labels must be a Series aligned with calibration rows.")
        if (not pd.api.types.is_numeric_dtype(y_calibration.dtype)
                or pd.api.types.is_bool_dtype(y_calibration.dtype)
                or pd.api.types.is_complex_dtype(y_calibration.dtype)):
            raise ValueError("Calibration labels must be finite real numeric values.")
        labels = y_calibration.to_numpy(dtype=float, na_value=np.nan)
        if not np.isfinite(labels).all():
            raise ValueError("Calibration labels must be finite real numeric values.")
        n = len(labels)
        rank = math.ceil(self.coverage * (n + 1))
        if not n or rank > n:
            raise ValueError("Insufficient calibration rows for a finite interval.")
        values = self._quantiles(X_calibration, [i / 1000 for i in range(1, 1000)])
        scores = np.full(n, 500, dtype=np.int64)
        for k in range(500):
            inside = (values[:, 499-k] <= labels) & (labels <= values[:, 499+k])
            scores[(scores == 500) & inside] = k
        selected = int(np.partition(scores, rank - 1)[rank - 1])
        if selected == 500:
            raise ValueError("Selected sentinel 500 requires an unbounded interval; finite support rejected.")
        self._selected_k = selected
        self.calibration_size_ = n
        self.calibration_rank_ = rank
        return self

    def predict(self, X_query):
        """Return lower/upper bounds in query order using one callback call."""
        if self._selected_k is None:
            raise ValueError("Call calibrate successfully before predict.")
        k = self._selected_k
        levels = [0.5] if k == 0 else [(500-k) / 1000, (500+k) / 1000]
        values = self._quantiles(X_query, levels)
        return pd.DataFrame({"lower": values[:, 0], "upper": values[:, -1]},
                            index=X_query.index)


__all__ = ["NestedQuantileIntervals"]
