"""Past-only direct multi-horizon reduction for regularly spaced series."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np
import pandas as pd


@dataclass
class ForecastContext:
    """Aligned model tables and row provenance."""

    X_context: pd.DataFrame
    y_context: pd.Series
    X_query: pd.DataFrame
    context_keys: pd.DataFrame
    query_keys: pd.DataFrame


@dataclass
class _History:
    series_id: str
    frequency: pd.DateOffset
    index: pd.DatetimeIndex
    values: np.ndarray
    feature_start: int
    lags: np.ndarray
    calendar: np.ndarray


def _is_integer(value):
    return isinstance(value, Integral) and not isinstance(value, bool)


def _calendar(index):
    iso = index.isocalendar()
    return np.column_stack((
        index.month, index.day, index.day_of_week, iso.week.to_numpy(dtype=int),
        index.hour, index.minute, index.second,
    ))


class ForecastContextBuilder:
    """Convert one series at a time. Lag 0 is the observation at the origin.

    Use one builder per series to reuse deterministic features at rolling
    cutoffs. Corrections or a shorter prefix cause a rebuild. Enable
    `pad_initial_lags` to fill unavailable leading lags with the first observation.
    """

    def __init__(
        self, *, lags=(0, 1, 2, 7), max_rows_per_horizon=None,
        reuse=True, pad_initial_lags=False,
    ):
        lags = tuple(lags)
        if not lags or any(not _is_integer(lag) or lag < 0 for lag in lags):
            raise ValueError("lags must be nonnegative integers")
        if len(set(lags)) != len(lags):
            raise ValueError("lags must be unique")
        if max_rows_per_horizon is not None and (
            not _is_integer(max_rows_per_horizon) or max_rows_per_horizon < 1
        ):
            raise ValueError("max_rows_per_horizon must be a positive integer")
        self._lags = np.array(lags, dtype=np.int64)
        self._first_origin = 0 if pad_initial_lags else max(lags)
        self._max_rows_per_horizon = max_rows_per_horizon
        self._reuse = reuse
        self._cache = None
        self._columns = [
            *(f"lag_{lag}" for lag in lags), "horizon", "month", "day",
            "dayofweek", "week", "hour", "minute", "second",
        ]

    def _prepare(self, past, series_id, frequency, feature_start):
        index = past.index
        values = past.to_numpy(dtype=float, na_value=np.nan, copy=True)
        if not np.isfinite(values).all():
            raise ValueError("observed values must be finite")
        cached = self._cache
        start = 0
        if (
            cached is not None and cached.series_id == series_id
            and cached.frequency == frequency
            and index[:len(cached.index)].equals(cached.index)
            and np.array_equal(values[:len(cached.values)], cached.values)
        ):
            start = len(cached.index)
        if start:
            extension = index[start:]
            if len(extension) and not extension.equals(
                pd.date_range(cached.index[-1], periods=len(extension) + 1, freq=frequency)[1:]
            ):
                raise ValueError("observed history must have the explicit regular frequency")
            if not len(extension) and feature_start == cached.feature_start:
                return cached
        elif not index.equals(pd.date_range(index[0], periods=len(index), freq=frequency)):
            raise ValueError("observed history must have the explicit regular frequency")

        # With a row budget, no feature before the earliest selected origin
        # can reach either model table. Lag lookups can still read earlier values.
        reuse_suffix = start and cached.feature_start <= feature_start < start
        compute_start = start if reuse_suffix else feature_start
        positions = np.arange(compute_start, len(index))
        lag_positions = positions[:, None] - self._lags
        # At a padded origin, use the first observation for unavailable lags.
        lag_values = values[np.maximum(lag_positions, 0)]
        calendar = _calendar(index[compute_start:])
        if reuse_suffix:
            keep = feature_start - cached.feature_start
            lag_values = np.concatenate((cached.lags[keep:], lag_values))
            calendar = np.concatenate((cached.calendar[keep:], calendar))
        result = _History(series_id, frequency, index.copy(), values, feature_start, lag_values, calendar)
        if self._reuse:
            self._cache = result
        return result

    def build(self, history, *, cutoff, horizon, freq, series_id="series"):
        """Read values through cutoff and generate future keys from the frequency.

        The observed prefix must be regular, finite, and long enough to provide
        at least one training example for every requested horizon.
        """
        if not isinstance(history, pd.Series) or not isinstance(history.index, pd.DatetimeIndex):
            raise ValueError("history must be a Series with a DatetimeIndex")
        if not history.index.is_unique or not history.index.is_monotonic_increasing:
            raise ValueError("timestamps must be unique and increasing")
        if not _is_integer(horizon) or horizon < 1:
            raise ValueError("horizon must be a positive integer")
        cutoff = pd.Timestamp(cutoff)
        past = history.loc[:cutoff]
        if past.empty or past.index[-1] != cutoff:
            raise ValueError("cutoff must be an observed timestamp")
        if len(past) <= self._first_origin + horizon:
            raise ValueError("history is too short for the lags and horizon")
        frequency = pd.tseries.frequencies.to_offset(freq)
        steps = np.arange(1, horizon + 1)
        stops = len(past) - steps
        starts = np.full(horizon, self._first_origin)
        if self._max_rows_per_horizon is not None:
            starts = np.maximum(starts, stops - self._max_rows_per_horizon)
        feature_start = int(starts[-1])
        data = self._prepare(past, series_id, frequency, feature_start)
        origins = np.concatenate([np.arange(a, b) for a, b in zip(starts, stops)])
        context_steps = np.repeat(steps, stops - starts)
        targets = origins + context_steps
        future = pd.date_range(cutoff, periods=horizon + 1, freq=frequency)[1:]

        return ForecastContext(
            X_context=pd.DataFrame(np.column_stack((
                data.lags[origins - data.feature_start], context_steps, data.calendar[targets - data.feature_start],
            )), columns=self._columns),
            y_context=pd.Series(data.values[targets], name="target"),
            X_query=pd.DataFrame(np.column_stack((
                np.repeat(data.lags[-1:], horizon, axis=0), steps, _calendar(future),
            )), columns=self._columns),
            context_keys=pd.DataFrame({
                "series_id": series_id, "origin": data.index[origins],
                "timestamp": data.index[targets], "horizon": context_steps,
            }),
            query_keys=pd.DataFrame({
                "series_id": series_id, "origin": cutoff, "timestamp": future,
                "horizon": steps,
            }),
        )


__all__ = ["ForecastContext", "ForecastContextBuilder"]
