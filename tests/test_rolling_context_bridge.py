"""Small injected capability fixtures; no model, network or sibling dependency."""

from dataclasses import replace
from types import SimpleNamespace
import tempfile
import unittest

import numpy as np
import pandas as pd

from tfm_toolkit.tools.evaluation.rolling_forecast_backtests import (
    ArtifactCache, ForecastSpec, Observation, Window, backtest,
)
from tfm_toolkit.tools.evaluation.rolling_forecast_backtests.context_bridge import (
    ForecastContextAdapter, QuantileBackendForecast, SynchronousQuantileBackendForecast,
)


def window(frequency="D", sentinel=999.):
    start = pd.Period("2020-01-01", freq=frequency)
    history = [Observation(int((start + t).ordinal), float(t), int((start + t).ordinal)) for t in range(12)]
    origin = int((start + 11).ordinal)
    return Window.from_observations(configuration=f"tiny/{frequency}/short", series_id="A", target="target",
        origin=origin, timestamps=tuple(int((start + t).ordinal) for t in (12, 13)), targets=(0., 0.),
        observations=history + [Observation(int((start + 12).ordinal), sentinel, int((start + 12).ordinal))])


class FakeBuilder:
    def __init__(self, mutate=None):
        self.mutate = mutate
        self.calls = []

    def build(self, history, *, cutoff, horizon, freq, series_id):
        self.calls.append((history.copy(), cutoff, horizon, freq, series_id))
        future = pd.date_range(cutoff, periods=horizon + 1, freq=freq)[1:]
        result = SimpleNamespace(
            X_context=pd.DataFrame({"lag": [history.iloc[0]], "horizon": [1.]}),
            y_context=pd.Series([history.iloc[1]]),
            X_query=pd.DataFrame({"lag": [history.iloc[-1]] * horizon, "horizon": range(1, horizon + 1)}),
            context_keys=pd.DataFrame(dict(series_id=[series_id], origin=[history.index[0]],
                timestamp=[history.index[1]], horizon=[1])),
            query_keys=pd.DataFrame(dict(series_id=[series_id] * horizon, origin=[cutoff] * horizon,
                timestamp=future, horizon=range(1, horizon + 1))))
        if self.mutate is not None:
            self.mutate(result)
        return result


class ContextBridgeTests(unittest.TestCase):
    def test_exact_period_start_dates_for_anchored_and_subhourly_frequencies(self):
        for frequency in ("M", "Q-DEC", "W-SUN", "15min", "D", "Y-DEC"):
            with self.subTest(frequency=frequency):
                fixture = window(frequency)
                builder = FakeBuilder()
                adapter = ForecastContextAdapter(builder, period_frequency=frequency)
                xc, yc, xq = adapter(fixture.inputs)
                history, cutoff, horizon, _, series = builder.calls[0]
                expected_history = [pd.Period(ordinal=o.timestamp, freq=frequency).start_time
                                    for o in fixture.inputs.history]
                self.assertEqual(history.index.tolist(), expected_history)
                self.assertEqual(cutoff, pd.Period(ordinal=fixture.inputs.origin, freq=frequency).start_time)
                self.assertEqual((horizon, series, len(xq)), (2, "A", 2))
                self.assertEqual(len(xc), len(yc))

    def test_future_mutations_do_not_change_builder_input_or_tables(self):
        builder = FakeBuilder()
        adapter = ForecastContextAdapter(builder, period_frequency="D")
        first = adapter(window(sentinel=999.).inputs)
        second = adapter(window(sentinel=-999.).inputs)
        for a, b in zip(first, second):
            self.assertTrue(a.equals(b))
        self.assertTrue(builder.calls[0][0].equals(builder.calls[1][0]))
        x = window().inputs
        bad = replace(x, history=x.history + (Observation(x.timestamps[0], 999., x.timestamps[0]),))
        with self.assertRaises(ValueError):
            adapter(bad)
        self.assertEqual(len(builder.calls), 2)

    def test_explicit_missing_policy_uses_only_preceding_observations(self):
        fixture = window()
        history = tuple(replace(o, value=None) if i in (0, 1, 5) else o
                        for i, o in enumerate(fixture.inputs.history))
        inputs = replace(fixture.inputs, history=history)
        builder = FakeBuilder()
        with self.assertRaisesRegex(ValueError, "finite"):
            ForecastContextAdapter(builder, period_frequency="D")(inputs)
        self.assertEqual(builder.calls, [])
        ForecastContextAdapter(builder, period_frequency="D", missing="ffill_zero")(inputs)
        values = builder.calls[0][0].tolist()
        self.assertEqual(values[:3], [0., 0., 2.])
        self.assertEqual(values[5], 4.)
        with self.assertRaisesRegex(ValueError, "missing"):
            ForecastContextAdapter(builder, period_frequency="D", missing="bfill")

    def test_covariates_irregular_and_incomplete_horizons_fail_before_build(self):
        x = window().inputs
        builder = FakeBuilder()
        adapter = ForecastContextAdapter(builder, period_frequency="D")
        for bad in (replace(x, history=x.history + (Observation(x.origin, 1., x.origin, "weather"),)),
                    replace(x, known_future=(Observation(x.timestamps[0], 1., x.origin, "weather"),)),
                    replace(x, history=x.history[:3] + x.history[4:]),
                    replace(x, timestamps=(x.timestamps[0], x.timestamps[1] + 1))):
            with self.assertRaises(ValueError):
                adapter(bad)
        self.assertEqual(builder.calls, [])

    def test_bad_query_metadata_fails_before_backend_creation(self):
        def wrong_date(c):
            c.query_keys.loc[0, "timestamp"] += pd.Timedelta(days=1)
        def wrong_origin(c):
            c.query_keys.loc[0, "origin"] -= pd.Timedelta(days=1)
        def wrong_series(c):
            c.query_keys.loc[0, "series_id"] = "B"
        def wrong_horizon(c):
            c.query_keys.loc[0, "horizon"] = 2
        def wrong_index(c):
            c.query_keys.index = [1, 2]
        def future_context(c):
            c.context_keys.loc[0, "timestamp"] = c.query_keys.loc[0, "timestamp"]
        def missing_metadata(c):
            c.query_keys = c.query_keys.drop(columns="origin")
        created = []
        for mutation in (wrong_date, wrong_origin, wrong_series, wrong_horizon,
                         wrong_index, future_context, missing_metadata):
            with self.subTest(mutation=mutation.__name__):
                adapter = ForecastContextAdapter(FakeBuilder(mutation), period_frequency="D")
                forecast = QuantileBackendForecast(lambda: created.append(True), adapter)
                with self.assertRaises(ValueError):
                    forecast(window().inputs)
        self.assertEqual(created, [])

    def test_quantile_native_shape_and_artifact_reuse(self):
        calls = dict(factory=0, prepare=0, predict=0)
        class Backend:
            def prepare_quantiles(self, X, y, levels):
                calls["prepare"] += 1
                def predict(query):
                    calls["predict"] += 1
                    return np.asarray([[q + float(v) for v in query["lag"]] for q in levels])
                return predict
        def factory():
            calls["factory"] += 1
            return Backend()
        builder = FakeBuilder()
        forecast = QuantileBackendForecast(factory, ForecastContextAdapter(builder, period_frequency="D"))
        first = window()
        data = [first, replace(first, inputs=replace(first.inputs, series_id="B"))]
        spec = ForecastSpec("fixture:quantiles", "1", "bridge-1")
        with tempfile.TemporaryDirectory() as directory:
            cold = backtest(data, spec=spec, forecast=forecast, cache=ArtifactCache(directory))
            warm = backtest(data, spec=spec, forecast=forecast, cache=ArtifactCache(directory))
        self.assertEqual(cold.rows, warm.rows)
        self.assertEqual((warm.forecast_calls, warm.cache_hits), (0, 2))
        self.assertEqual(calls, dict(factory=2, prepare=2, predict=2))
        self.assertEqual(len(builder.calls), 2)
        median = next(r["prediction"] for r in cold.rows if r["quantile"] == .5)
        point = next(r["prediction"] for r in cold.rows if r["quantile"] is None)
        self.assertEqual(point, median)

    def test_bad_quantile_capability_or_shape_fails(self):
        adapter = ForecastContextAdapter(FakeBuilder(), period_frequency="D")
        for levels in ((.1, .9), (.5, .1), (.5, .5), (.1, float("nan"), .5)):
            with self.assertRaises(ValueError):
                QuantileBackendForecast(object, adapter, levels)
        with self.assertRaisesRegex(ValueError, "ForecastContextAdapter"):
            QuantileBackendForecast(object, lambda inputs: (None, None, None))
        class Backend:
            def __init__(self, output):
                self.output = output
            def prepare_quantiles(self, X, y, levels):
                return lambda query: self.output
        for output in (np.ones((2, 9)), np.ones((9, 1)), np.full((9, 2), np.nan)):
            with self.assertRaisesRegex(ValueError, "shape"):
                QuantileBackendForecast(lambda: Backend(output), adapter)(window().inputs)
        with self.assertRaisesRegex(ValueError, "capability"):
            QuantileBackendForecast(object, adapter)(window().inputs)


class SynchronousBridgeTests(unittest.TestCase):
    def test_refits_each_window_without_stale_context_or_shared_output_buffers(self):
        class ResidentBackend:
            def __init__(self):
                self.calls = []
                self.buffer = np.empty((3, 2))
            def forecast_quantiles(self, X, y, query, levels):
                self.calls.append((X.copy(), y.copy(), query.copy(), levels))
                fitted = float(X.iloc[-1, 0] + y.iloc[-1])
                for row, level in enumerate(levels):
                    self.buffer[row] = fitted + query["lag"].to_numpy() + level
                return self.buffer
        backend = ResidentBackend()
        adapter = ForecastContextAdapter(FakeBuilder(), period_frequency="D")
        bridge = SynchronousQuantileBackendForecast(backend, adapter, (.1, .5, .9))
        original = window().inputs
        shifted = replace(original, history=tuple(replace(o, value=o.value + 100.) for o in original.history))
        first = bridge(original)
        first_point = first.point
        second = bridge(shifted)
        third = bridge(original)
        self.assertEqual(len(backend.calls), 3)
        self.assertEqual(first.point, first_point)
        self.assertEqual(first, third)
        self.assertEqual(second.point, tuple(value + 300. for value in first.point))
        self.assertFalse(backend.calls[0][1].equals(backend.calls[1][1]))
        self.assertEqual(first.point, dict(first.quantiles)[.5])
        self.assertIs(bridge.backend, backend)

    def test_provenance_is_validated_before_synchronous_model_invocation(self):
        class Backend:
            calls = 0
            def forecast_quantiles(self, X, y, query, levels):
                self.calls += 1
                return np.ones((len(levels), len(query)))
        def malformed(context):
            context.query_keys.loc[0, "series_id"] = "wrong series"
        backend = Backend()
        bridge = SynchronousQuantileBackendForecast(backend,
            ForecastContextAdapter(FakeBuilder(malformed), period_frequency="D"))
        with self.assertRaisesRegex(ValueError, "query keys"):
            bridge(window().inputs)
        self.assertEqual(backend.calls, 0)

    def test_wrong_shape_nonfinite_and_deferred_outputs_are_rejected(self):
        class Backend:
            def __init__(self, output):
                self.output, self.calls = output, 0
            def forecast_quantiles(self, X, y, query, levels):
                self.calls += 1
                return self.output
        adapter = ForecastContextAdapter(FakeBuilder(), period_frequency="D")
        for output in (np.ones((2,9)), np.ones((9,1)), np.full((9,2), np.nan),
                       np.full((9,2), np.inf), lambda query: np.ones((9,2)), [["invalid"]]):
            backend = Backend(output)
            with self.subTest(output=type(output)):
                with self.assertRaises(ValueError):
                    SynchronousQuantileBackendForecast(backend,adapter)(window().inputs)
                self.assertEqual(backend.calls,1)
        with self.assertRaisesRegex(ValueError,"capability"):
            SynchronousQuantileBackendForecast(object(),adapter)
        with self.assertRaisesRegex(ValueError,"ForecastContextAdapter"):
            SynchronousQuantileBackendForecast(Backend(None),lambda inputs:None)
        for levels in ((.1,.9),(.5,.1),(.5,.5),(.1,.5,float("nan"))):
            with self.assertRaisesRegex(ValueError,"Quantiles"):
                SynchronousQuantileBackendForecast(Backend(None),adapter,levels)

    def test_resident_bridge_is_skipped_on_artifact_hits(self):
        class Backend:
            calls = 0
            def forecast_quantiles(self, X, y, query, levels):
                self.calls += 1
                return np.array([[float(y.iloc[0]) + q] * len(query) for q in levels])
        backend = Backend()
        adapter = ForecastContextAdapter(FakeBuilder(),period_frequency="D")
        bridge = SynchronousQuantileBackendForecast(backend,adapter)
        first = window()
        data = [first,replace(first,inputs=replace(first.inputs,series_id="B"))]
        spec = ForecastSpec("fixture:resident","1","synchronous-1")
        with tempfile.TemporaryDirectory() as directory:
            cold = backtest(data,spec=spec,forecast=bridge,cache=ArtifactCache(directory))
            warm = backtest(list(reversed(data)),spec=spec,forecast=bridge,cache=ArtifactCache(directory))
        self.assertEqual(backend.calls,2)
        self.assertEqual((warm.forecast_calls,warm.cache_hits),(0,2))
        self.assertEqual(cold.rows,warm.rows)


if __name__ == "__main__":
    unittest.main()
