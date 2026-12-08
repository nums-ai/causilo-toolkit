"""Held-out regression calibration, independent of the prediction backend."""

from collections.abc import Callable
import math

import numpy as np
import pandas as pd


def _vector(values, name):
    array = np.asarray(values, dtype=float)
    if array.ndim != 1 or not np.isfinite(array).all():
        raise ValueError(f"{name} must be a finite numeric vector.")
    return array


def conformal_radius(scores, coverage=0.9):
    """Finite-sample order statistic; reject insufficient calibration support.

    No interpolated percentile or clipped rank: an unsupported finite interval
    must not silently replace the required infinite conformal bound.
    """
    values = _vector(scores, "scores")
    if isinstance(coverage, bool) or not 0 < coverage < 1:
        raise ValueError("coverage must be between zero and one.")
    rank = math.ceil((len(values) + 1) * coverage)
    if not len(values) or rank > len(values):
        raise ValueError("Insufficient calibration rows for a finite interval.")
    return float(np.partition(values, rank - 1)[rank - 1])


class RegressionIntervals:
    """Calibrate a frozen prepared predictor on separate held-out rows.

    ``predictor.predict`` supplies points. Optional ``quantiles`` is a callable
    returning an index-aligned DataFrame with lower/upper native quantiles at
    (1-coverage)/2 and (1+coverage)/2. It must use the same fitted model.
    The caller owns proper-train/calibration separation and must not refit the
    predictor or change its outputs after calibration.
    """

    def __init__(self, predictor, *, coverage=0.9, quantiles: Callable | None = None,
                 scale: Callable | str | None = None, scale_floor=1e-12):
        if isinstance(coverage, bool) or not np.isscalar(coverage) or not np.isfinite(coverage) or not 0 < coverage < 1:
            raise ValueError("coverage must be between zero and one.")
        if quantiles is not None and not callable(quantiles):
            raise ValueError("quantiles must be a callable returning native bands.")
        self.predictor = predictor
        self.coverage = coverage
        self.quantiles = quantiles
        if isinstance(scale, str):
            if scale != "native_width" or quantiles is None:
                raise ValueError("native_width scale requires a native quantile callable.")
        elif scale is not None and not callable(scale):
            raise ValueError("scale must be a callable, native_width, or None.")
        if not np.isscalar(scale_floor) or not np.isfinite(scale_floor) or scale_floor <= 0:
            raise ValueError("scale_floor must be finite and strictly positive.")
        self.scale = scale
        self.scale_floor = scale_floor
        self._radius = None

    def _scales(self, X, lower, upper):
        if self.scale is None:
            return np.ones(len(X))
        if isinstance(self.scale, str):
            return np.maximum(upper - lower, self.scale_floor)
        values = self.scale(X)
        if not isinstance(values, pd.Series) or not values.index.equals(X.index):
            raise ValueError("Scales must be a Series aligned with query rows.")
        values = _vector(values, "scales")
        if np.any(values <= 0):
            raise ValueError("Scales must be strictly positive.")
        return values

    def _bands(self, X):
        if self.quantiles is None:
            point = self.predictor.predict(X)
            if not isinstance(point, pd.Series) or not point.index.equals(X.index):
                raise ValueError("Predictions must be a Series aligned with query rows.")
            values = _vector(point, "predictions")
            return values, values
        bands = self.quantiles(X)
        if not isinstance(bands, pd.DataFrame) or not bands.index.equals(X.index):
            raise ValueError("Quantiles must be a DataFrame aligned with query rows.")
        if list(bands.columns) != ["lower", "upper"]:
            raise ValueError("Quantiles must have lower and upper columns, in that order.")
        lower, upper = _vector(bands.lower, "lower"), _vector(bands.upper, "upper")
        if np.any(lower > upper):
            raise ValueError("Native quantiles must not cross.")
        return lower, upper

    def calibrate(self, X_calibration, y_calibration):
        """Prepare residual or CQR correction without fitting the predictor."""
        if not isinstance(y_calibration, pd.Series) or not y_calibration.index.equals(X_calibration.index):
            raise ValueError("Calibration labels must be a Series aligned with calibration rows.")
        labels = _vector(y_calibration, "calibration labels")
        if not len(labels) or math.ceil((len(labels) + 1) * self.coverage) > len(labels):
            raise ValueError("Insufficient calibration rows for a finite interval.")
        lower, upper = self._bands(X_calibration)
        scores = np.maximum(lower - labels, labels - upper) / self._scales(X_calibration, lower, upper)
        radius = conformal_radius(scores, self.coverage)
        self._radius = radius
        return self

    def predict(self, X_query):
        """Return lower/upper bounds preserving query order and duplicate indices."""
        if self._radius is None:
            raise ValueError("Call calibrate before predict.")
        lower, upper = self._bands(X_query)
        correction = self._radius * self._scales(X_query, lower, upper)
        lower, upper = lower - correction, upper + correction
        if not np.isfinite(lower).all() or not np.isfinite(upper).all():
            raise ValueError("Interval bounds must remain finite.")
        if np.any(lower > upper):
            raise ValueError("CQR correction produced an empty interval.")
        return pd.DataFrame({"lower": lower, "upper": upper}, index=X_query.index)


__all__ = ["RegressionIntervals", "conformal_radius"]
