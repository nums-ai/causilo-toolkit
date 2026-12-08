"""Bounded five-window/three-configuration paired model workload fixtures."""

from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

from tfm_toolkit.tools.evaluation.rolling_forecast_backtests import (
    ArtifactCache, Forecast, ForecastSpec, Observation, Window, backtest,
)
from tfm_toolkit.tools.evaluation.rolling_forecast_backtests.fev_workflow import WindowCoverage
from tfm_toolkit.tools.evaluation.rolling_forecast_backtests.model_workload import (
    _load, forecast_id, run_model_workload, serialize_forecast,
)


def windows():
    return [Window.from_observations(configuration="fixture/D/short", series_id=str(i), target="target",
        origin=3, timestamps=(4, 5), targets=(float(i + 4), None),
        observations=[Observation(t, float(i + t), t) for t in range(4)]) for i in range(5)]


def forecast(offset):
    def predict(inputs):
        value = inputs.history[-1].value + offset
        return Forecast((value, value), ((.1, (value - 1, value - 1)),
                                         (.5, (value, value)), (.9, (value + 1, value + 1))))
    return predict


def configurations():
    original = [(ForecastSpec("fixture:native", "1", "1", json.dumps({"setting":i})), forecast(i))
                for i in range(3)]
    changed = (replace(original[0][0], implementation_revision="2"), forecast(100))
    return original, changed


class ModelWorkloadTests(unittest.TestCase):
    def test_three_arm_workload_counts_outputs_interruption_and_persistent_cache(self):
        specs, changed = configurations()
        sync_calls = []
        source_calls = {"official":0, "fev":0}
        def official():
            source_calls["official"] += 1
            return iter(windows()), {"status":"official synthetic fixture", "windows":5}
        def native():
            source_calls["fev"] += 1
            return reversed(windows()), WindowCoverage(native_windows=5)
        with tempfile.TemporaryDirectory() as directory:
            report = run_model_workload(official, native, forecasts=specs, changed_forecast=changed,
                output_root=directory, repetitions=1, sync=lambda:sync_calls.append(True))
            self.assertEqual(report["scope"], "bounded model workflow pilot; full97 adoption unverified")
            self.assertEqual(report["warmup"]["forecast_calls"], 4)
            self.assertEqual(report["interruption"]["stop_after"], 6)
            self.assertEqual(report["fev_coverage"]["native_windows"], 5)
            self.assertEqual(report["peak_rss"]["status"], "unmeasured")
            self.assertEqual(source_calls, {"official":13, "fev":7})
            self.assertEqual(len(sync_calls), 4 * 2 + 3 * 6 * 2)
            measured = {(m["arm"],m["scenario"]):m for m in report["measurements"]}
            for arm in ("stock_fev", "toolkit", "artifact_cache"):
                self.assertEqual(measured[(arm,"cold")]["forecast_calls"], 15)
                self.assertEqual(measured[(arm,"model_change")]["forecast_calls"], 15 if arm == "stock_fev" else 5)
                self.assertEqual(measured[(arm,"warm")]["forecast_calls"], 15 if arm == "stock_fev" else 0)
                self.assertEqual(measured[(arm,"scorer_only")]["forecast_calls"], 15 if arm == "stock_fev" else 0)
                self.assertEqual(measured[(arm,"interrupted")]["forecast_calls"], 6)
                self.assertEqual(measured[(arm,"restart")]["forecast_calls"], 15 if arm == "stock_fev" else 9)
                self.assertEqual(measured[(arm,"interruption_total")]["forecast_calls"], 21 if arm == "stock_fev" else 15)
                self.assertEqual(measured[(arm,"interrupted")]["output_artifact"], None)
                cold = json.loads(Path(measured[(arm,"cold")]["output_artifact"]).read_text())
                model = json.loads(Path(measured[(arm,"model_change")]["output_artifact"]).read_text())
                rescored = json.loads(Path(measured[(arm,"scorer_only")]["output_artifact"]).read_text())
                self.assertEqual(len(cold["rows"]), 5 * 3 * 2 * 4)
                self.assertEqual(len({(r["forecast_id"],r["series_id"],r["timestamp"],r["quantile"]) for r in cold["rows"]}), 120)
                self.assertNotEqual(cold["rows"], model["rows"])
                self.assertEqual(model["rows"], rescored["rows"])
                self.assertEqual(model["tensors"], rescored["tensors"])
                self.assertNotEqual(model["scores"], rescored["scores"])
            self.assertTrue((Path(directory)/"report.json").exists())
            evidence = json.loads(Path(report["evidence_checkpoint"]).read_text())
            self.assertEqual(evidence["status"], "complete")
            self.assertEqual(evidence["measurements"], report["measurements"])
            self.assertIn("diagnostic", report["interruption"]["timing_boundary_limitation"])
            def forbidden(inputs):
                self.fail("Persistent cache attempted unchanged forecast recomputation")
            reopened = backtest(windows(), spec=specs[1][0], forecast=forbidden,
                cache=ArtifactCache(Path(directory)/"repetition-0/toolkit/cache"))
            self.assertEqual((reopened.cache_hits,reopened.forecast_calls), (5,0))
            with self.assertRaisesRegex(ValueError,"empty"):
                run_model_workload(official,native,forecasts=specs,changed_forecast=changed,
                                   output_root=directory,repetitions=1)

    def test_two_window_tuple_remains_a_plain_window_iterable(self):
        expected = windows()[:2]
        actual, coverage = _load(lambda: tuple(reversed(expected)))
        self.assertEqual(actual, expected)
        self.assertEqual(coverage, {"status": "unreported"})

    def test_completed_warmup_evidence_survives_later_warmup_failure(self):
        specs, changed = configurations()
        def failed(inputs):
            raise RuntimeError("later warmup failed")
        specs[1] = (specs[1][0], failed)
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(RuntimeError, "later warmup"):
                run_model_workload(windows, windows, forecasts=specs, changed_forecast=changed,
                                   output_root=directory, repetitions=1)
            evidence = json.loads((Path(directory) / "evidence.json").read_text())
            self.assertEqual(evidence["warmup"]["forecast_calls"], 1)
            self.assertEqual(evidence["warmup"]["measurements"][0]["forecast_id"], forecast_id(specs[0][0]))
            self.assertEqual(evidence["active_stage"], {"phase": "warmup", "forecast_id": forecast_id(specs[1][0])})
            self.assertEqual(len(evidence["original_forecasts"]), 3)
            self.assertFalse((Path(directory) / "report.json").exists())

    def test_completed_measurement_evidence_survives_next_scenario_failure(self):
        specs, changed = configurations()
        calls = 0
        def native():
            nonlocal calls
            calls += 1
            if calls == 3:  # preflight, completed cold, then failed warm
                raise RuntimeError("later source generation failed")
            return windows()
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(RuntimeError, "later source"):
                run_model_workload(windows, native, forecasts=specs, changed_forecast=changed,
                    output_root=directory, repetitions=1, warmup=False)
            evidence = json.loads((Path(directory) / "evidence.json").read_text())
            self.assertEqual(len(evidence["measurements"]), 1)
            completed = evidence["measurements"][0]
            self.assertEqual((completed["arm"], completed["scenario"], completed["forecast_calls"]),
                             ("stock_fev", "cold", 15))
            self.assertTrue(Path(completed["output_artifact"]).exists())
            self.assertEqual(evidence["active_stage"], {"phase": "workflow", "repetition": 0,
                                                       "arm": "stock_fev", "scenario": "warm"})
            self.assertIn("diagnostic", evidence["interruption"]["timing_boundary_limitation"])
            self.assertFalse((Path(directory) / "report.json").exists())

    def test_source_history_parity_is_checked_before_model_calls(self):
        specs, changed = configurations()
        data = windows()
        first = data[0]
        data[0] = replace(first, inputs=replace(first.inputs, history=(
            replace(first.inputs.history[0], value=999.),) + first.inputs.history[1:]))
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(AssertionError,"history"):
                run_model_workload(windows,lambda:data,forecasts=specs,changed_forecast=changed,
                                   output_root=directory,repetitions=1)

    def test_invalid_configuration_identities_and_backend_rejected(self):
        original, changed = configurations()
        cases = [(original[:2],changed), ([original[0]]*3,changed),
                 (original,original[0]), (original,(replace(changed[0],backend="other:backend"),changed[1]))]
        for specs, replacement in cases:
            with self.subTest(specifications=specs), tempfile.TemporaryDirectory() as directory:
                with self.assertRaises(ValueError):
                    run_model_workload(windows,windows,forecasts=specs,changed_forecast=replacement,
                                       output_root=directory,repetitions=1)

    def test_duplicate_window_identity_rejected(self):
        specs,changed=configurations()
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError,"unique"):
                run_model_workload(lambda:[windows()[0]]*2,windows,forecasts=specs,
                    changed_forecast=changed,output_root=directory,repetitions=1)

    def test_common_serializer_has_exact_toolkit_fields_and_forecast_identity(self):
        specs,_=configurations()
        spec,fn=specs[0]
        data=windows()[0]
        actual=serialize_forecast(data,fn(data.inputs),spec)
        with tempfile.TemporaryDirectory() as directory:
            result=backtest([data],spec=spec,forecast=fn,cache=ArtifactCache(directory))
        for row in result.rows:
            row.setdefault("forecast_id",forecast_id(spec))
        self.assertEqual(actual,result.rows)
        self.assertEqual(set(actual[0]),{"backend","forecast_id","configuration","series_id","target",
                                        "origin","timestamp","quantile","prediction","actual"})


if __name__ == "__main__":
    unittest.main()
