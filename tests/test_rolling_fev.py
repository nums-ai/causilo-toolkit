"""Tiny native FEV/GluonTS parity fixtures and independent cache contracts."""

from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

from tfm_toolkit.tools.evaluation.rolling_forecast_backtests import (
    Forecast, ForecastSpec, Observation, Window,
)
from tfm_toolkit.tools.evaluation.rolling_forecast_backtests.fev_workflow import (
    PerWindowCache, UnsupportedFEVInput, WindowCoverage, iter_fev_windows,
    run_cached_workflow,
)

try:
    import datasets
    import fev
    import numpy as np
    import pandas as pd
    from gluonts.dataset.common import ListDataset
    from gluonts.dataset.split import split
    from tfm_toolkit.tools.evaluation.rolling_forecast_backtests.official import windows_from_test_data
except ImportError as error:
    REFERENCE_IMPORT_ERROR = str(error)
else:
    REFERENCE_IMPORT_ERROR = None


SPEC = ForecastSpec("fixture:same", "weights-1", "code-1", '{"seed":0}')


def fixtures():
    return [Window.from_observations(configuration="fixture/D/short",
        series_id=str(i), target="target", origin=2, timestamps=(3, 4),
        observations=(Observation(1, float(i), 1), Observation(2, float(i + 1), 2)),
        targets=(3., None)) for i in range(5)]


def predict(inputs):
    last = inputs.history[-1].value
    return Forecast((last, last), ((.1, (last - 1, last - 1)),
                                   (.5, (last, last)), (.9, (last + 1, last + 1))))


class ComparatorTests(unittest.TestCase):
    def test_reuse_target_and_scorer_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            cold = run_cached_workflow(fixtures(), spec=SPEC, forecast=predict, directory=directory,
                                       scorer=lambda w, p: {"version": 1.})
            warm = run_cached_workflow(reversed(fixtures()), spec=SPEC, forecast=predict, directory=directory,
                                       scorer=lambda w, p: {"version": 2.})
            self.assertEqual(cold.forecast_calls, 5)
            self.assertEqual((warm.cache_hits, warm.forecast_calls), (5, 0))
            self.assertEqual(cold.forecasts, warm.forecasts)
            self.assertNotEqual(cold.scores, warm.scores)
            targets = [replace(w, targets=(10., 11.)) for w in fixtures()]
            rescored = run_cached_workflow(targets, spec=SPEC, forecast=predict, directory=directory)
            self.assertEqual(rescored.forecast_calls, 0)
            self.assertEqual(rescored.windows[0].targets, (10., 11.))

    def test_independent_identity_invalidation(self):
        with tempfile.TemporaryDirectory() as directory:
            run_cached_workflow(fixtures(), spec=SPEC, forecast=predict, directory=directory)
            data = fixtures()
            x = data[0].inputs
            data[0] = replace(data[0], inputs=replace(x, history=(
                replace(x.history[0], value=5.), x.history[1])))
            changed = run_cached_workflow(data, spec=SPEC, forecast=predict, directory=directory)
            self.assertEqual((changed.forecast_calls, changed.cache_hits), (1, 4))
            for name, value in (("backend", "fixture:other"), ("model_revision", "weights-2"),
                    ("implementation_revision", "code-2"), ("settings_json", '{"seed":1}')):
                result = run_cached_workflow(fixtures(), spec=replace(SPEC, **{name: value}),
                    forecast=predict, directory=directory)
                self.assertEqual(result.forecast_calls, 5)

    def test_restart_and_corrupt_completed_artifact(self):
        with tempfile.TemporaryDirectory() as directory:
            def stop(count):
                if count == 2:
                    raise InterruptedError("40 percent")
            with self.assertRaises(InterruptedError):
                run_cached_workflow(fixtures(), spec=SPEC, forecast=predict,
                                    directory=directory, after_window=stop)
            (Path(directory) / ".uncommitted-abandoned").write_text("partial")
            resumed = run_cached_workflow(fixtures(), spec=SPEC, forecast=predict, directory=directory)
            self.assertEqual((resumed.cache_hits, resumed.forecast_calls), (2, 3))
            with tempfile.TemporaryDirectory() as clean:
                reference = run_cached_workflow(fixtures(), spec=SPEC, forecast=predict, directory=clean)
            self.assertEqual(resumed.forecasts, reference.forecasts)
            cache = PerWindowCache(directory)
            path = Path(directory) / (cache.key(fixtures()[0].inputs, SPEC) + ".json")
            payload = json.loads(path.read_text())
            payload["forecast"]["point"][0] += 10
            path.write_text(json.dumps(payload))
            with self.assertRaisesRegex(ValueError, "Invalid comparator"):
                run_cached_workflow(fixtures(), spec=SPEC, forecast=predict, directory=directory)

    def test_duplicate_identity_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                run_cached_workflow([fixtures()[0]] * 2, spec=SPEC, forecast=predict, directory=directory)

    def test_serialized_fallback_is_explicit_and_counted(self):
        coverage = WindowCoverage()
        with self.assertRaisesRegex(ValueError, "explicit reason"):
            list(iter_fev_windows("fixture/D/short", None, frequency="D",
                                  serialized_windows=fixtures()))
        result = list(iter_fev_windows("fixture/D/short", None, frequency="D", coverage=coverage,
            serialized_windows=fixtures(), fallback_reason="irregular source timestamps unsupported by FEV"))
        self.assertEqual(result, fixtures())
        self.assertEqual((coverage.native_windows, coverage.serialized_windows), (0, 5))
        self.assertEqual(len(coverage.fallback_reasons), 1)


@unittest.skipIf(REFERENCE_IMPORT_ERROR is not None, REFERENCE_IMPORT_ERROR or "")
class NativeFEVTests(unittest.TestCase):
    def test_native_matches_official_windows_history_and_missing_targets(self):
        for frequency in ("D", "M", "15min"):
            with self.subTest(frequency=frequency), tempfile.TemporaryDirectory() as directory:
                rows, entries = [], []
                for item, length in (("B", 14), ("A", 16)):
                    start = pd.Period("2020-01-01", freq=frequency)
                    timestamps = [(start + t).to_timestamp() for t in range(length)]
                    values = [float(t) for t in range(length)]
                    values[-2] = float("nan")
                    rows.append(dict(id=item, timestamp=timestamps, target=values))
                    entries.append(dict(item_id=item, start=start, target=np.array(values)))
                path = Path(directory) / "tiny.parquet"
                datasets.Dataset.from_list(rows).to_parquet(path)
                task = fev.Task(dataset_path=str(path), horizon=2, num_windows=2,
                                initial_cutoff=-4, window_step_size=2)
                coverage = WindowCoverage()
                actual = list(iter_fev_windows("tiny/track", task, frequency=frequency, coverage=coverage))
                _, template = split(ListDataset(entries, freq=frequency), offset=-4)
                reference = list(windows_from_test_data("tiny/track", template.generate_instances(
                    prediction_length=2, windows=2, distance=2)))
                self.assertEqual(sorted(actual, key=lambda w: w.inputs.key),
                                 sorted(reference, key=lambda w: w.inputs.key))
                self.assertEqual((coverage.native_windows, coverage.serialized_windows), (4, 0))
                streaming_coverage = WindowCoverage()
                streamed = list(iter_fev_windows("tiny/track", task, frequency=frequency,
                    coverage=streaming_coverage, aligned_rows=True))
                self.assertEqual(sorted(streamed, key=lambda w: w.inputs.key),
                                 sorted(reference, key=lambda w: w.inputs.key))
                self.assertEqual((streaming_coverage.native_windows,
                                  streaming_coverage.serialized_windows), (4, 0))

    def test_native_covariates_require_explicit_policy(self):
        task = fev.Task(dataset_path="unused.parquet", target="target", known_dynamic_columns=["weather"])
        with self.assertRaises(UnsupportedFEVInput):
            list(iter_fev_windows("tiny/track", task, frequency="D"))

    def test_irregular_native_failure_does_not_silently_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "irregular.parquet"
            datasets.Dataset.from_list([dict(id="A", timestamp=[pd.Timestamp("2020-01-01"),
                pd.Timestamp("2020-01-02"), pd.Timestamp("2020-01-04"), pd.Timestamp("2020-01-08")],
                target=[1., 2., 3., 4.])]).to_parquet(path)
            coverage = WindowCoverage()
            with self.assertRaises((AssertionError, ValueError)):
                list(iter_fev_windows("tiny/irregular", fev.Task(dataset_path=str(path)),
                                      frequency="D", coverage=coverage))
            self.assertEqual((coverage.native_windows, coverage.serialized_windows), (0, 0))


if __name__ == "__main__":
    unittest.main()
