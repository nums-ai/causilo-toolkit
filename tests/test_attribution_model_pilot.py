"""Tiny scalar stubs audit pilot records without Torch or model execution."""

import importlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from tfm_toolkit.backends.attribution import BoundScalar, PreparedAttributionBackend
from tfm_toolkit.tools.interpretation.per_prediction_feature_attribution import model_smoke as pilot


class ModelPilotTests(unittest.TestCase):
    def test_module_import_and_fixtures_do_not_require_torch(self):
        with patch.dict(sys.modules, {"torch": None}):
            importlib.reload(pilot)
            first, second = pilot.fixtures()
        self.assertEqual(first[0], "regression")
        self.assertEqual(second[0], "classification")
        for task, context, labels, query in (first, second):
            self.assertEqual(context.shape, (64, 3))
            self.assertEqual(query.shape, (1, 3))
            self.assertTrue(context.dtypes.equals(query.dtypes))
            self.assertTrue(labels.index.equals(context.index))
        self.assertIsInstance(second[1].category.dtype, pd.CategoricalDtype)
        self.assertEqual(second[2].nunique(), 2)

    def test_fresh_class_binding_is_included_in_native_request_counts(self):
        context = pd.DataFrame({"x": [0., 1.]})
        proba = lambda frame: np.tile([.2, .8], (len(frame), 1))
        prepared = PreparedAttributionBackend("classification", context.columns, proba,
            classes=["no", "yes"], predict_label=lambda frame: ["yes"] * len(frame))
        original = prepared.scalar_for(context.iloc[[0]])

        def fake_method(scalar, background, query, method, budget, batch_size, seed, *,
                        expected_prediction=None):
            scalar(query)
            return np.array([0.]), .8, 1, 1, .002

        with patch.object(pilot, "run_method", side_effect=fake_method):
            record = pilot._request(prepared, context, context.iloc[[0]], original, "shap", 42)
        self.assertEqual(record["binding_requests"], 2)
        self.assertEqual(record["binding_scored_rows"], 2)
        self.assertEqual(record["requests"], 3)
        self.assertEqual(record["scored_rows"], 3)
        self.assertEqual(record["game_requests"], 1)
        self.assertEqual(record["attribution_ms"], 2.)

    def test_changed_class_is_rejected_before_attribution(self):
        prepared = SimpleNamespace(requests=0, scored_rows=0,
            scalar_for=lambda q: BoundScalar(lambda frame: frame.x, 0, "no"))
        query = pd.DataFrame({"x": [1.]})
        with patch.object(pilot, "run_method") as run, self.assertRaisesRegex(ValueError, "Class binding changed"):
            pilot._request(prepared, query, query, BoundScalar(None, 1, "yes"), "shap", 42)
        run.assert_not_called()

    def test_audit_preserves_exact_table_and_partial_results_after_baseline_failure(self):
        context = pd.DataFrame({"x": np.linspace(0., 1., 32)})
        query = pd.DataFrame({"x": [2.]})
        prepared = PreparedAttributionBackend("regression", context.columns, lambda frame: frame.x)
        case = {"dataset": "fixture_regression", "task": "regression"}
        output = {"queries": [], "records": [], "method_failures": []}
        checkpoints = []

        def fake_method(scalar, background, query, method, budget, batch_size, seed, *,
                        expected_prediction=None):
            if method == "shapiq":
                raise ImportError("deliberately unavailable baseline")
            scalar(query)
            return np.array([1.5]), .5, 1, 1, .001

        with patch.object(pilot, "run_method", side_effect=fake_method):
            pilot.audit_case(prepared, context, query, case, output,
                             checkpoint=lambda: checkpoints.append(len(output["records"])))
        self.assertEqual(len(output["queries"]), 1)
        np.testing.assert_allclose(output["queries"][0]["coalition_values"], [.5, 2.])
        np.testing.assert_allclose(output["queries"][0]["oracle_values"], [1.5])
        self.assertEqual(len(output["records"]), 3 * 5)
        self.assertEqual(case["game_parity"]["samples"], 16)
        self.assertEqual(case["status"], "completed_with_method_failures")
        self.assertEqual(len(output["method_failures"]), 1)
        self.assertIn("unavailable baseline", output["method_failures"][0]["reason"])
        self.assertEqual(checkpoints[0], 0)  # Oracle saved before optional baselines.
        self.assertEqual(checkpoints[-1], 15)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pilot.json"
            pilot._save(path, output)
            self.assertEqual(len(json.loads(path.read_text())["records"]), 15)
            self.assertFalse(path.with_suffix(".json.tmp").exists())


if __name__ == "__main__":
    unittest.main()
