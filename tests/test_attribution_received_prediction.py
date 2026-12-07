"""Tiny CPU contracts for the received-prediction execution path."""

import sys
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


if __name__ == "__main__":
    unittest.main()
