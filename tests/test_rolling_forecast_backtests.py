import dataclasses
import json
import subprocess
import sys
import tempfile
import unittest

from tfm_toolkit.tools.evaluation.rolling_forecast_backtests import (
    ArtifactCache, Forecast, ForecastSpec, Observation, Window, backtest,
)


SPEC = ForecastSpec("fixture:deterministic", "1", "1")


def windows():
    return [Window.from_observations(
        configuration="synthetic/irregular/short", series_id=str(series), target="y",
        origin=origin, timestamps=(origin + 2, origin + 5), targets=(4., None),
        observations=[Observation(t, float(t), t) for t in range(12)] + [
            Observation(origin + 2, 7., origin - 1, "calendar"),
            Observation(origin + 2, 999., origin + 3, "delayed"),
        ],
    ) for series in range(2) for origin in (3, 6, 9)]


def predict(x):
    assert all(o.available_at <= x.origin for o in x.history + x.known_future)
    assert all(o.timestamp <= x.origin for o in x.history)
    assert all(o.feature != "target" for o in x.known_future)
    value = float(sum(o.value or 0 for o in x.history))
    return Forecast((value,) * len(x.timestamps), ((.1, (value - 1,) * 2),
                                                (.5, (value,) * 2), (.9, (value + 1,) * 2)))


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.cache = ArtifactCache(self.directory.name)

    def run_case(self, data=None, spec=SPEC, **kwargs):
        return backtest(windows() if data is None else data, spec=spec,
                        forecast=predict, cache=self.cache, **kwargs)

    def test_cold_warm_and_canonical_keys(self):
        cold = self.run_case()
        warm = self.run_case(list(reversed(windows())))
        self.assertEqual(cold.forecast_calls, 6)
        self.assertEqual((warm.forecast_calls, warm.cache_hits), (0, 6))
        self.assertEqual(cold.rows, warm.rows)
        self.assertEqual(cold.forecasts, warm.forecasts)
        keys = [tuple(row[k] for k in ("configuration", "series_id", "target", "origin",
                                      "timestamp", "quantile")) for row in cold.rows]
        self.assertEqual(len(keys), len(set(keys)))
        self.assertEqual(len(keys), 6 * 2 * 4)

    def test_restart_after_fixed_40_percent(self):
        data = windows()[:5]
        def interrupt(count):
            if count == 2:
                raise InterruptedError("40%")
        with self.assertRaises(InterruptedError):
            self.run_case(data, after_window=interrupt)
        resumed = self.run_case(data)
        self.assertEqual((resumed.cache_hits, resumed.forecast_calls), (2, 3))
        with tempfile.TemporaryDirectory() as clean:
            reference = backtest(data, spec=SPEC, forecast=predict, cache=ArtifactCache(clean))
        self.assertEqual(reference.rows, resumed.rows)

    def test_dependency_invalidation_and_scorer_only_reuse(self):
        self.run_case()
        rescore = self.run_case(scorer=lambda w, p: {"test": 1.})
        self.assertEqual(rescore.forecast_calls, 0)
        revised_targets = [dataclasses.replace(w, targets=(8., 9.)) for w in windows()]
        self.assertEqual(self.run_case(revised_targets).forecast_calls, 0)
        data = windows()
        x = data[0].inputs
        data[0] = dataclasses.replace(data[0], inputs=dataclasses.replace(
            x, history=(dataclasses.replace(x.history[0], value=100.),) + x.history[1:]))
        self.assertEqual(self.run_case(data).forecast_calls, 1)
        for field, value in (("settings_json", '{"seed": 2}'), ("model_revision", "2"),
                             ("implementation_revision", "2"), ("backend", "other:fixture")):
            self.assertEqual(self.run_case(spec=dataclasses.replace(SPEC, **{field: value})).forecast_calls, 6)

    def test_future_mutation_does_not_change_inputs_or_scores(self):
        def build(sentinel):
            return Window.from_observations(configuration="a", series_id="b", target="y",
                origin=2, timestamps=(3,), targets=(3.,), observations=[
                    Observation(1, 1., 1), Observation(3, sentinel, 3),
                    Observation(1, sentinel, 4, "late"),
                    Observation(3, 10., 1, "known")])
        self.assertEqual(build(99.).inputs, build(-99.).inputs)
        self.assertEqual(len(build(99.).inputs.known_future), 1)
        self.assertEqual(len(build(99.).inputs.history), 1)

    def test_invalid_windows_and_forecasts_fail(self):
        x = windows()[0].inputs
        for replacement in (dict(timestamps=(5, 5)), dict(timestamps=(2, 3)),
                            dict(history=x.history + (Observation(10, 1., 10),))):
            with self.assertRaises(ValueError):
                Window(dataclasses.replace(x, **replacement), (1., 2.))
        for result in (Forecast((1.,)), Forecast((float("nan"), 1.)),
                       Forecast((1., 2.), ((.9, (1., 2.)), (.1, (1., 2.))))):
            with self.assertRaises(ValueError):
                result.validate(2)
        with self.assertRaises(ValueError):
            self.run_case([windows()[0], windows()[0]])

    def test_corruption_is_not_silent_recomputation(self):
        self.run_case()
        path = next(self.cache.path.glob("*.json"))
        payload = json.loads(path.read_text())
        payload["forecast"]["point"][0] += 1
        path.write_text(json.dumps(payload))
        with self.assertRaisesRegex(ValueError, "Corrupt"):
            self.run_case()

    def test_scorer_failure_keeps_completed_prediction(self):
        def failure(w, p):
            raise RuntimeError("scorer")
        with self.assertRaises(RuntimeError):
            self.run_case(scorer=failure)
        self.assertEqual(self.run_case().cache_hits, 1)

    def test_sequences_are_snapshotted_and_crossed_outputs_can_replay(self):
        from tfm_toolkit.tools.evaluation.rolling_forecast_backtests import ForecastInput
        source = [Observation(1, 1., 1)]
        x = ForecastInput("a", "b", "y", 2, [3], source, [])
        window = Window(x, [1.])
        source.append(Observation(4, 99., 4))
        self.assertEqual(len(window.inputs.history), 1)
        point = [1.]
        prediction = Forecast(point, ((.1, [3.]), (.9, [2.])))
        point[0] = 99.
        prediction.validate(1)
        self.assertEqual(prediction.point, (1.,))

    def test_predictor_bridge_uses_fresh_predictor_per_uncached_window(self):
        import pandas as pd
        from tfm_toolkit import Predictor
        from tfm_toolkit.tools.evaluation.rolling_forecast_backtests.predictor import PredictorForecast
        prepared = []
        class MeanBackend:
            def prepare(self, X, y):
                prepared.append(len(X))
                return lambda q: pd.Series(y.mean(), index=q.index)
        def build(x):
            X = pd.DataFrame({"time": [o.timestamp for o in x.history]})
            y = pd.Series([o.value for o in x.history], index=X.index)
            return X, y, pd.DataFrame({"time": x.timestamps})
        bridge = PredictorForecast(lambda: Predictor(backend=MeanBackend()), build)
        cold = backtest(windows(), spec=SPEC, forecast=bridge, cache=self.cache)
        warm = backtest(windows(), spec=SPEC, forecast=bridge, cache=self.cache)
        self.assertEqual(len(prepared), 6)
        self.assertEqual(cold.rows, warm.rows)

    def test_process_exit_before_and_after_atomic_replace(self):
        # Bounded child processes die during commit, not through normal cleanup.
        script = '''
import os, sys
from tfm_toolkit.tools.evaluation.rolling_forecast_backtests import ArtifactCache, Forecast
cache = ArtifactCache(sys.argv[1])
original = os.replace
def terminate(source, destination):
    if sys.argv[2] == "after":
        original(source, destination)
    os._exit(17)
os.replace = terminate
cache.put("a" * 64, Forecast((1.,)))
'''
        for boundary in ("before", "after"):
            with tempfile.TemporaryDirectory() as directory:
                child = subprocess.run([sys.executable, "-c", script, directory, boundary], timeout=10)
                self.assertEqual(child.returncode, 17)
                cache = ArtifactCache(directory)
                if boundary == "before":
                    self.assertIsNone(cache.get("a" * 64, 1))
                else:
                    self.assertEqual(cache.get("a" * 64, 1), Forecast((1.,)))


if __name__ == "__main__":
    unittest.main()
