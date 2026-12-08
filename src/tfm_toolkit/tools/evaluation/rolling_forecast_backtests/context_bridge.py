"""Dependency-injected forecast-context and native quantile capability bridges.

The context builder is supplied by the caller; this module neither bundles nor
imports a forecasting-context implementation or a provider runtime.
"""

import numpy as np
import pandas as pd

from .replay import Forecast, Window


class ForecastContextAdapter:
    """Convert cutoff-safe Period ordinals to an injected builder's tables.

    ``builder.build(history, cutoff=..., horizon=..., freq=..., series_id=...)``
    must return X_context, y_context, X_query, context_keys and query_keys.
    ``period_frequency`` is the original GluonTS Period frequency, not a
    DatetimeIndex offset. Period starts are used consistently for anchored
    month/quarter/week frequencies. Only target observations are supported.

    ``missing='raise'`` rejects missing observed targets. ``'ffill_zero'`` fills
    within the already released prefix only, with zero for leading missing
    values; it never backfills from a later observation. Record this policy and
    the builder's settings/revision in the forecast specification cache identity.
    """

    def __init__(self, builder, *, period_frequency, missing="raise"):
        if not callable(getattr(builder, "build", None)):
            raise ValueError("Supply a context builder exposing build().")
        if missing not in ("raise", "ffill_zero"):
            raise ValueError("missing must be 'raise' or 'ffill_zero'.")
        self.builder = builder
        self.period_frequency = period_frequency
        self.missing = missing

    def __call__(self, inputs):
        # Revalidate the public forecasting boundary even when called directly,
        # without assuming it has passed through backtest(). No labels are used.
        Window(inputs, (None,) * len(inputs.timestamps))
        if inputs.known_future or any(o.feature != "target" for o in inputs.history):
            raise ValueError("This context bridge supports target-only inputs; covariates need an explicit adapter.")
        history = inputs.history
        if not history or history[-1].timestamp != inputs.origin:
            raise ValueError("Origin must be the last observed target timestamp.")
        history_times = np.fromiter((o.timestamp for o in history), dtype=np.int64, count=len(history))
        if np.any(history_times[1:] <= history_times[:-1]):
            raise ValueError("History timestamps must be unique and increasing.")
        origin = pd.Period(ordinal=inputs.origin, freq=self.period_frequency)
        expected_periods = pd.period_range(origin + 1, periods=len(inputs.timestamps), freq=origin.freq)
        if inputs.timestamps != tuple(int(t) for t in expected_periods.asi8):
            raise ValueError("Requested timestamps must be the complete consecutive forecast horizon.")
        first = pd.Period(ordinal=history[0].timestamp, freq=self.period_frequency)
        periods = pd.period_range(first, periods=len(history), freq=first.freq)
        if not np.array_equal(history_times, periods.asi8):
            raise ValueError("Observed history must have the declared regular Period frequency.")
        index = periods.to_timestamp()
        # Infer the Datetime offset from Period starts, rather than passing M/Q/W
        # directly: anchored period-end offsets would shift the generated keys.
        sample = pd.period_range(origin, periods=3).to_timestamp()
        frequency = pd.infer_freq(sample)
        if frequency is None:
            raise ValueError("Cannot infer a regular start-of-period frequency.")
        values = pd.Series([o.value for o in history], index=index, dtype=float, name="target")
        if self.missing == "ffill_zero":
            values = values.ffill().fillna(0.)
        if not np.isfinite(values.to_numpy()).all():
            raise ValueError("Observed targets must be finite under the selected missing policy.")
        cutoff = origin.start_time
        expected_dates = expected_periods.to_timestamp()
        context = self.builder.build(values, cutoff=cutoff, horizon=len(expected_dates),
                                     freq=frequency, series_id=inputs.series_id)
        self._validate(context, inputs, index, cutoff, expected_dates)
        return context.X_context, context.y_context, context.X_query

    @staticmethod
    def _validate(context, inputs, history_dates, cutoff, expected_dates):
        names = ("X_context", "y_context", "X_query", "context_keys", "query_keys")
        if any(not hasattr(context, name) for name in names):
            raise ValueError("Builder must return model tables and full context/query provenance.")
        xc, yc, xq = context.X_context, context.y_context, context.X_query
        ck, qk = context.context_keys, context.query_keys
        if not all(isinstance(t, pd.DataFrame) for t in (xc, xq, ck, qk)) or not isinstance(yc, pd.Series):
            raise ValueError("Builder tables must be DataFrames with a Series of labels.")
        if not xc.columns.equals(xq.columns) or not xc.columns.is_unique:
            raise ValueError("Context and query feature columns must align uniquely.")
        if not len(xc) or not xc.index.is_unique or not xq.index.is_unique:
            raise ValueError("Builder context must be nonempty and table indices unique.")
        if not xc.index.equals(yc.index) or not xc.index.equals(ck.index) or not xq.index.equals(qk.index):
            raise ValueError("Model table and provenance row indices must align exactly.")
        required = {"series_id", "origin", "timestamp", "horizon"}
        if not required <= set(qk.columns) or not required <= set(ck.columns):
            raise ValueError("Builder provenance requires series_id, origin, timestamp and horizon.")
        if len(xq) != len(expected_dates) or len(qk) != len(expected_dates):
            raise ValueError("Builder query must cover exactly the requested horizon.")
        try:
            query_dates = pd.DatetimeIndex(qk["timestamp"])
            query_origins = pd.DatetimeIndex(qk["origin"])
            context_dates = pd.DatetimeIndex(ck["timestamp"])
            context_origins = pd.DatetimeIndex(ck["origin"])
        except (TypeError, ValueError) as error:
            raise ValueError("Builder provenance timestamps must be valid dates.") from error
        if (not query_dates.equals(expected_dates) or query_dates.hasnans
                or not all(t == cutoff for t in query_origins)
                or qk["series_id"].tolist() != [inputs.series_id] * len(expected_dates)
                or qk["horizon"].tolist() != list(range(1, len(expected_dates) + 1))):
            raise ValueError("Builder query keys differ from requested series/origin/dates/horizons.")
        if (ck["series_id"].tolist() != [inputs.series_id] * len(ck)
                or context_dates.hasnans or context_origins.hasnans
                or not context_dates.isin(history_dates).all()
                or not context_origins.isin(history_dates).all()
                or not (context_dates > context_origins).all()
                or not (context_dates <= cutoff).all()):
            raise ValueError("Builder context provenance must use only the released history.")
        if not np.isfinite(yc.to_numpy(dtype=float)).all():
            raise ValueError("Builder labels must be finite.")


class QuantileBackendForecast:
    """Prepare one fresh backend per call using a provider-neutral capability.

    ``backend_factory()`` returns an object exposing
    ``prepare_quantiles(X_context, y_context, levels) -> callable(X_query)``.
    The callable returns a finite numeric array with shape (quantiles, horizon),
    in the supplied quantile order. Point output is the native 0.5 median.
    Pass a ForecastContextAdapter as context_builder. Context/query provenance
    is validated by that adapter before
    backend creation, preparation or prediction. Forecast artifact reuse remains
    the responsibility of backtest(), which skips this callable on cache hits.
    """

    def __init__(self, backend_factory, context_builder, quantiles=tuple(i / 10 for i in range(1, 10))):
        levels = tuple(float(q) for q in quantiles)
        if (not levels or levels != tuple(sorted(set(levels))) or .5 not in levels
                or any(not np.isfinite(q) or not 0 < q < 1 for q in levels)):
            raise ValueError("Quantiles must increase uniquely inside (0,1) and include 0.5.")
        if not callable(backend_factory) or not isinstance(context_builder, ForecastContextAdapter):
            raise ValueError("Supply a backend factory and a ForecastContextAdapter for provenance validation.")
        self.backend_factory = backend_factory
        self.context_builder = context_builder
        self.quantiles = levels

    def __call__(self, inputs):
        xc, yc, xq = self.context_builder(inputs)
        if len(xq) != len(inputs.timestamps):
            raise ValueError("Context adapter must produce exactly one query per requested timestamp.")
        backend = self.backend_factory()
        capability = getattr(backend, "prepare_quantiles", None)
        if not callable(capability):
            raise ValueError("Backend must expose native prepare_quantiles capability.")
        prepared = capability(xc, yc, self.quantiles)
        if not callable(prepared):
            raise ValueError("prepare_quantiles must return a prediction callable.")
        result = np.asarray(prepared(xq), dtype=float)
        if result.shape != (len(self.quantiles), len(inputs.timestamps)) or not np.isfinite(result).all():
            raise ValueError("Native quantile output must be finite with shape (quantiles, horizon).")
        forecast = Forecast(tuple(result[self.quantiles.index(.5)]), tuple(
            (q, tuple(result[i])) for i, q in enumerate(self.quantiles)))
        forecast.validate(len(inputs.timestamps))
        return forecast


class SynchronousQuantileBackendForecast:
    """Forecast with one explicit backend whose weights may remain resident.

    ``backend.forecast_quantiles(X_context, y_context, X_query, levels)`` must
    synchronously refit/use the supplied context and return a numeric (q, h)
    array. The bridge never stores a deferred prediction callback. The caller
    owns the backend's residency policy, version, settings and single-caller
    lifecycle; record these in ForecastSpec and use the same policy in each
    benchmark arm. This does not change QuantileBackendForecast's fresh-prepare
    semantics. Artifact reuse remains owned by backtest().
    """

    def __init__(self, backend, context_builder, quantiles=tuple(i / 10 for i in range(1, 10))):
        levels = tuple(float(q) for q in quantiles)
        if (not levels or levels != tuple(sorted(set(levels))) or .5 not in levels
                or any(not np.isfinite(q) or not 0 < q < 1 for q in levels)):
            raise ValueError("Quantiles must increase uniquely inside (0,1) and include 0.5.")
        if not isinstance(context_builder, ForecastContextAdapter):
            raise ValueError("Supply a ForecastContextAdapter for provenance validation.")
        if not callable(getattr(backend, "forecast_quantiles", None)):
            raise ValueError("Backend must expose synchronous forecast_quantiles capability.")
        self.backend = backend
        self.context_builder = context_builder
        self.quantiles = levels

    def __call__(self, inputs):
        xc, yc, xq = self.context_builder(inputs)
        if len(xq) != len(inputs.timestamps):
            raise ValueError("Context adapter must produce exactly one query per requested timestamp.")
        raw = self.backend.forecast_quantiles(xc, yc, xq, self.quantiles)
        if callable(raw):
            raise ValueError("Synchronous forecast_quantiles must return an array, not a deferred callable.")
        try:
            result = np.asarray(raw, dtype=float)
        except (TypeError, ValueError) as error:
            raise ValueError("Native quantile output must be a finite numeric (quantiles, horizon) array.") from error
        if result.shape != (len(self.quantiles), len(inputs.timestamps)) or not np.isfinite(result).all():
            raise ValueError("Native quantile output must be finite with shape (quantiles, horizon).")
        # Convert now to immutable scalar tuples so a resident backend's next
        # fit/prediction cannot mutate an earlier forecast through shared buffers.
        forecast = Forecast(tuple(float(v) for v in result[self.quantiles.index(.5)]), tuple(
            (q, tuple(float(v) for v in result[i])) for i, q in enumerate(self.quantiles)))
        forecast.validate(len(inputs.timestamps))
        return forecast
