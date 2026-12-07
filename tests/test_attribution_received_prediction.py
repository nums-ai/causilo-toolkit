"""Tiny CPU contracts for the received-prediction execution path."""

from copy import deepcopy
import io
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from tfm_toolkit.backends.attribution import PreparedAttributionBackend
from tfm_toolkit.tools.interpretation.per_prediction_feature_attribution import benchmark
from tfm_toolkit.tools.interpretation.per_prediction_feature_attribution import tabarena_benchmark as runner


class ReceivedPredictionTests(unittest.TestCase):
    def setUp(self):
        self.background = pd.DataFrame({"x": [0., 1.]})
        self.query = pd.DataFrame({"x": [2.]})

    def test_all_methods_reject_wrong_received_prediction_before_optional_execution(self):
        for method in ("exact", "permutation", "no_reuse", "shap", "shap_game", "shapiq"):
            with self.subTest(method=method), self.assertRaisesRegex(ValueError, "received prediction"):
                benchmark.run_method(lambda f: f.x, self.background, self.query,
                    method, 4, 1, 42, expected_prediction=99.)

    def test_received_precheck_counts_one_extra_row_and_request_for_core_and_baselines(self):
        def fake_shap(predict, background, query, *args):
            predict(query)
            return np.array([1.5]), .5, 1, 1, 0.

        class Result(dict):
            baseline_value = .5

        class Kernel:
            def __init__(self, **kwargs):
                pass

            def approximate(self, *, budget, game):
                game(np.array([[False], [True]]))
                return Result({(0,): 1.5})

        with patch("tfm_toolkit.tools.interpretation.per_prediction_feature_attribution.shap_baseline.run_shap",
                   side_effect=fake_shap), patch.dict(sys.modules,
                   {"shapiq.approximator": SimpleNamespace(KernelSHAP=Kernel)}):
            for method in ("exact", "permutation", "no_reuse", "shap", "shapiq"):
                counts = []
                def predict(frame):
                    counts.append(len(frame))
                    return frame.x
                plain = benchmark.run_method(predict, self.background, self.query, method, 4, 1, 42)
                counts.clear()
                checked = benchmark.run_method(predict, self.background, self.query, method, 4, 1, 42,
                                               expected_prediction=2.)
                self.assertEqual(checked[2], plain[2] + 1, method)
                self.assertEqual(checked[3], plain[3] + 1, method)
                self.assertEqual(checked[2], len(counts), method)
                self.assertEqual(checked[3], sum(counts), method)
                self.assertGreater(checked[4], 0.)

    def test_reference_enforces_received_prediction(self):
        with patch.object(runner, "REFERENCE_BUDGETS", (4,)):
            values, history = runner.reference(lambda f: f.x, self.background, self.query, 1,
                                               expected_prediction=2.)
            np.testing.assert_allclose(values, [1.5])
            self.assertEqual(history[0]["predictions"], [2.] * 3)
            with self.assertRaisesRegex(ValueError, "received prediction"):
                runner.reference(lambda f: f.x, self.background, self.query, 1,
                                 expected_prediction=3.)

    def test_reference_retains_actual_padded_native_costs(self):
        prepared = PreparedAttributionBackend("regression", self.background.columns,
            lambda frame: frame.x, native_batch_rows=4)
        scalar = prepared.scalar_for(self.query)
        with patch.object(runner, "REFERENCE_BUDGETS", (4,)):
            _, history = runner.reference(scalar, self.background, self.query, 4,
                expected_prediction=2., cost_counter=prepared)
        stage = history[0]
        self.assertEqual(stage["requests"], prepared.requests)
        self.assertEqual(stage["scored_rows"], prepared.scored_rows)
        self.assertEqual(stage["scored_rows"], 4 * stage["requests"])
        self.assertGreater(stage["scored_rows"], stage["game_scored_rows"])

    def test_singleton_runner_never_requires_native_eight_row_call(self):
        sizes = []
        def predict(frame):
            sizes.append(len(frame))
            if len(frame) != 1:
                raise ValueError("native batches unsupported")
            return frame.x
        prepared = PreparedAttributionBackend("regression", self.background.columns, predict)
        args = SimpleNamespace(output="unused.json", cache=None, backend="causilo",
                               resolved_backend_options={"regression": {}}, queries=1,
                               repeats=1, batch_size=1)
        payload = {"coverage": [{"dataset": "tiny", "queries_completed": 0}],
                   "queries": [], "records": [], "method_failures": []}
        def method(scalar, background, query, *args, expected_prediction=None):
            self.assertEqual(expected_prediction, 2.)
            scalar(query)
            return np.array([1.5]), .5, 1, 1, .001
        torch = SimpleNamespace(cuda=SimpleNamespace(reset_peak_memory_stats=lambda: None,
                                                     max_memory_allocated=lambda: 0))
        with patch.dict(sys.modules, {"torch": torch}), \
             patch.object(runner, "load_task", return_value=(self.background, pd.Series([0., 1.]),
                          self.background, self.query, {})), \
             patch.object(runner, "prepare_attribution_backend", return_value=prepared), \
             patch.object(runner, "run_method", side_effect=method), patch.object(runner, "save"):
            runner.run_dataset({"dataset_name": "tiny", "problem_type": "regression"}, args, payload)
        self.assertEqual(payload["coverage"][0]["status"], "completed")
        self.assertTrue(sizes)
        self.assertEqual(set(sizes), {1})


    def test_oracle_only_saves_exact_and_full_width_evidence_without_any_method_calls(self):
        for width in (1, 11):
            with self.subTest(width=width):
                background = pd.DataFrame({"x": [0., 1.], **{f"z{i}": [0., 0.] for i in range(width - 1)}})
                query = background.iloc[[0]].copy()
                query["x"] = 2.
                prepared = PreparedAttributionBackend("regression", background.columns, lambda f: f.x)
                args = SimpleNamespace(output="unused.json", cache=None, backend="causilo",
                    resolved_backend_options={"regression": {}}, queries=1, repeats=20, batch_size=1,
                    oracle_only=True)
                payload = {"coverage": [{"dataset": "tiny", "queries_completed": 0}],
                           "queries": [], "records": [], "method_failures": []}
                snapshots = []
                history = [{"requests": 3, "scored_rows": 6, "elapsed_seconds": .01}]
                torch = SimpleNamespace(cuda=SimpleNamespace(reset_peak_memory_stats=lambda: None,
                                                             max_memory_allocated=lambda: 0))
                with patch.dict(sys.modules, {"torch": torch}), \
                     patch.object(runner, "load_task", return_value=(background, pd.Series([0., 1.]),
                                  background, query, {"split": "official_stub"})), \
                     patch.object(runner, "prepare_attribution_backend", return_value=prepared), \
                     patch.object(runner, "reference", return_value=(np.array([1.5] + [0.] * (width - 1)), history)) as reference, \
                     patch.object(runner, "run_method") as methods, \
                     patch.object(runner, "save", side_effect=lambda path, data: snapshots.append(deepcopy(data))):
                    runner.run_dataset({"dataset_name": "tiny", "problem_type": "regression"}, args, payload)
                methods.assert_not_called()  # Includes warmups, not just timed repeats.
                status = payload["coverage"][0]
                self.assertEqual((status["status"], status["queries_completed"]), ("completed", 1))
                self.assertEqual((payload["records"], payload["method_failures"]), ([], []))
                saved = payload["queries"][0]
                self.assertEqual(saved["prediction"], 2.)
                self.assertTrue(saved["game_parity"]["passed"])
                self.assertGreater(saved["oracle_cost"]["requests"], 0)
                self.assertTrue(any(len(s["queries"]) == 1 and s["coverage"][0]["queries_completed"] == 1
                                    for s in snapshots))
                if width == 1:
                    reference.assert_not_called()
                    np.testing.assert_allclose(saved["coalition_values"], [.5, 2.])
                else:
                    reference.assert_called_once()
                    self.assertEqual(reference.call_args.kwargs["expected_prediction"], 2.)
                    self.assertIsNone(saved["coalition_values"])
                    self.assertEqual(saved["reference_history"], history)

    def test_oracle_only_keeps_completed_query_when_later_original_prediction_is_nonfinite(self):
        queries = pd.DataFrame({"x": [2., float("nan")]})
        args = SimpleNamespace(output="unused.json", cache=None, backend="causilo",
            resolved_backend_options={"regression": {}}, queries=2, repeats=20, batch_size=1,
            oracle_only=True)
        prepared = PreparedAttributionBackend("regression", self.background.columns, lambda f: f.x)
        payload = {"coverage": [{"dataset": "tiny", "queries_completed": 0}],
                   "queries": [], "records": [], "method_failures": []}
        torch = SimpleNamespace(cuda=SimpleNamespace(reset_peak_memory_stats=lambda: None,
                                                     max_memory_allocated=lambda: 0))
        with patch.dict(sys.modules, {"torch": torch}), \
             patch.object(runner, "load_task", return_value=(self.background, pd.Series([0., 1.]),
                          self.background, queries, {})), \
             patch.object(runner, "prepare_attribution_backend", return_value=prepared), \
             patch.object(runner, "run_method") as methods, patch.object(runner, "save"):
            runner.run_dataset({"dataset_name": "tiny", "problem_type": "regression"}, args, payload)
        self.assertEqual(payload["coverage"][0]["status"], "failed")
        self.assertEqual(payload["coverage"][0]["queries_completed"], 1)
        self.assertIn("finite", payload["coverage"][0]["reason"])
        self.assertEqual(payload["coverage"][0]["attribution_endpoint_totals"]["requests"], prepared.requests)
        self.assertEqual(payload["coverage"][0]["attribution_endpoint_totals"]["scored_rows"], prepared.scored_rows)
        self.assertEqual(len(payload["queries"]), 1)
        self.assertEqual(payload["records"], [])
        methods.assert_not_called()

    def test_phase_costs_reconcile_actual_padding_and_include_failed_warmups(self):
        prepared = PreparedAttributionBackend("regression", self.background.columns,
                                              lambda frame: frame.x, native_batch_rows=4)
        # A counter snapshot taken after fit must exclude any earlier passes.
        prepared.requests, prepared.scored_rows = 7, 28
        args = SimpleNamespace(output="unused.json", cache=None, backend="causilo",
            resolved_backend_options={"regression": {}}, queries=1, repeats=1, batch_size=3)
        payload = {"coverage": [{"dataset": "tiny", "queries_completed": 0}],
                   "queries": [], "records": [], "method_failures": []}
        def method(scalar, background, query, method, budget, batch_size, seed, *, expected_prediction):
            scalar(query)
            if method == "shapiq":
                raise RuntimeError("warmup failed after native endpoint")
            return np.array([1.5]), .5, 1, 1, .001
        torch = SimpleNamespace(cuda=SimpleNamespace(reset_peak_memory_stats=lambda: None,
                                                     max_memory_allocated=lambda: 0))
        with patch.dict(sys.modules, {"torch": torch}), \
             patch.object(runner, "load_task", return_value=(self.background, pd.Series([0., 1.]),
                          self.background, self.query, {})), \
             patch.object(runner, "prepare_attribution_backend", return_value=prepared), \
             patch.object(runner, "BUDGETS", ()), \
             patch.object(runner, "run_method", side_effect=method), patch.object(runner, "save"):
            runner.run_dataset({"dataset_name": "tiny", "problem_type": "regression"}, args, payload)
        status = payload["coverage"][0]
        self.assertEqual(status["status"], "completed_with_method_failures")
        query = payload["queries"][0]
        self.assertEqual(query["initial_prediction_cost"]["requests"], 1)
        self.assertEqual(query["initial_prediction_cost"]["scored_rows"], 4)
        self.assertEqual(query["repeated_query_parity_cost"]["requests"], 3)
        self.assertEqual(query["repeated_query_parity_cost"]["scored_rows"], 12)
        warmups = payload["warmups"]
        self.assertEqual(len(warmups), 10)
        failed = [record for record in warmups if record["status"] == "failed"]
        self.assertEqual(len(failed), 3)
        self.assertEqual({record["method"] for record in failed}, {"shapiq"})
        for record in failed:
            self.assertEqual((record["requests"], record["scored_rows"]), (1, 4))
            self.assertIsNone(record["game_requests"])
            self.assertIn("after native endpoint", record["reason"])
        for record in warmups:
            self.assertGreaterEqual(record["elapsed_ms"], 0.)
            if record["status"] == "completed":
                self.assertEqual((record["game_requests"], record["game_scored_rows"]), (1, 1))
        costs = [query["initial_prediction_cost"], query["repeated_query_parity_cost"], query["oracle_cost"],
                 {"requests": query["game_parity"]["native_requests"],
                  "scored_rows": query["game_parity"]["native_scored_rows"]}, *warmups, *payload["records"]]
        total = status["attribution_endpoint_totals"]
        for field in ("requests", "scored_rows"):
            self.assertEqual(total[field], sum(cost[field] for cost in costs))
        self.assertEqual(total["requests"], prepared.requests - 7)
        self.assertEqual(total["scored_rows"], prepared.scored_rows - 28)
        self.assertEqual(total["scored_rows"], total["requests"] * 4)
        self.assertIn("fit_internal_passes_excluded", total["scope"])
        self.assertEqual(total["elapsed_scope"], "post_fit_attribution_wall_time")
        for field in ("initial_prediction_cost", "repeated_query_parity_cost", "game_parity"):
            self.assertGreaterEqual(query[field]["elapsed_seconds"], 0.)

    def test_oracle_only_cli_retains_51_coverage_cells_and_explicit_non_timing_scope(self):
        rows = [{"dataset_name": f"dataset_{i}", "task_id_str": str(i + 1), "num_features": "1"}
                for i in range(51)]
        snapshots = []
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(sys, "argv", ["runner", "--backend", "causilo", "--oracle-only",
                  "--commit", "a" * 40, "--output", str(Path(directory) / "run.json")]), \
             patch.dict(sys.modules, {"torch": SimpleNamespace(cuda=SimpleNamespace(get_device_name=lambda: "stub CUDA"))}), \
             patch.object(runner, "manifest", return_value=rows), \
             patch.object(runner, "execution_identity", return_value={"job_id": "stub"}), \
             patch.object(runner, "verify_source", return_value={"commit": "a" * 40}), \
             patch.object(runner, "version", side_effect=lambda p: {"shap": "0.54.1", "shapiq": "1.9.0",
                         "openml": "0.15.1", "numpy": "2.5.5", "pandas": "2.3.3"}[p]), \
             patch.object(runner, "run_dataset") as run, \
             patch.object(runner, "save", side_effect=lambda path, data: snapshots.append(deepcopy(data))), \
             patch("sys.stdout", new_callable=io.StringIO) as log:
            runner.main()
        self.assertEqual(run.call_count, 51)
        payload = snapshots[0]
        self.assertEqual(len(payload["coverage"]), 51)
        self.assertEqual(payload["scope"], "oracle_collection")
        self.assertEqual(payload["acceptance"], "not_assessed_oracle_collection_no_timings")
        self.assertTrue(payload["config"]["oracle_only"])
        self.assertEqual(payload["source"]["commit"], "a" * 40)
        self.assertIn("0 timed records intentional", log.getvalue())



if __name__ == "__main__":
    unittest.main()
