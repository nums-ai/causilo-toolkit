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
        case = {"dataset": "fixture_regression", "task": "regression", "backend": "kumo"}
        output = {"queries": [], "records": [], "method_failures": []}
        checkpoints = []

        def fake_method(scalar, background, query, method, budget, batch_size, seed, *,
                        expected_prediction=None):
            self.assertEqual(batch_size, 1)
            if method == "shapiq":
                raise ImportError("deliberately unavailable baseline")
            scalar(query)
            return np.array([1.5]), .5, 1, 1, .001

        with patch.object(pilot, "run_method", side_effect=fake_method):
            pilot.audit_case(prepared, context, query, case, output,
                             checkpoint=lambda: checkpoints.append(len(output["records"])), batch_size=1)
        self.assertEqual(len(output["queries"]), 1)
        np.testing.assert_allclose(output["queries"][0]["coalition_values"], [.5, 2.])
        np.testing.assert_allclose(output["queries"][0]["oracle_values"], [1.5])
        self.assertEqual(len(output["records"]), 3 * 5)
        self.assertEqual({record["backend"] for record in output["records"]}, {"kumo"})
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


class GenericPilotTests(unittest.TestCase):
    def test_profiles_merge_without_mutating_defaults_and_reject_reserved_options(self):
        self.assertEqual(pilot._backend_options("kumo", "{}"),
                         {"size": "small", "num_estimators": 1, "regression_output": "q500"})
        options = pilot._backend_options("tabpfn", '{"n_estimators": 2}')
        self.assertEqual(options["n_estimators"], 2)
        self.assertEqual(pilot.BACKEND_PROFILES["tabpfn"]["n_estimators"], 1)
        self.assertEqual(options["fit_mode"], "fit_with_cache")
        for bad in ('[]', '{"native_batch_rows": 32}', '{"device": "cpu"}',
                    '{"random_state": 99}'):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                pilot._backend_options("tabpfn", bad)

    def test_tabpfn_resolution_downloads_only_immutable_approved_default(self):
        download = unittest.mock.Mock(return_value="/cache/approved.safetensors")
        with patch.dict(sys.modules, {"huggingface_hub": SimpleNamespace(hf_hub_download=download)}):
            options = pilot._tabpfn_options({"n_estimators": 1})
            download.assert_called_once_with(repo_id="Prior-Labs/tabpfn_3_5",
                filename=pilot.TABPFN_FILENAME, revision=pilot.TABPFN_REVISION)
            self.assertEqual(options["checkpoint_revision"], pilot.TABPFN_REVISION)
            download.reset_mock()
            local = pilot._tabpfn_options({"model_path": "/approved/local", "checkpoint_revision": "a" * 40})
            self.assertEqual(local["model_path"], "/approved/local")
            download.assert_not_called()
            with self.assertRaisesRegex(ValueError, "approved base revision"):
                pilot._tabpfn_options({"checkpoint_revision": "a" * 40})
            download.assert_not_called()

    def run_main_stub(self, directory, backend, *, cuda=True, wrong_version=False, fixed=4):
        output = Path(directory) / (backend + "-" + str(cuda) + str(wrong_version) + str(fixed) + ".json")
        versions = {"causilo": "1.5.1", "tabpfn": "10.3.0", "structured-data-models": "0.3.0",
                    "torch": "2.15.0+cu132", "numpy": "2.5.5", "pandas": "2.3.3",
                    "shap": "0.54.1", "shapiq": "1.9.0"}
        if wrong_version:
            versions["tabpfn"] = "wrong"
        torch = SimpleNamespace(__version__="2.15.0+cu132", version=SimpleNamespace(cuda="13.2"),
            cuda=SimpleNamespace(is_available=lambda: cuda, device_count=lambda: 1,
                get_device_name=lambda i: "stub CUDA", reset_peak_memory_stats=lambda: None,
                max_memory_allocated=lambda: 0, empty_cache=lambda: None))
        argv = ["pilot", "--backend", backend, "--batch-size", "1", "--commit", "a" * 40,
                "--output", str(output), "--budget", "16", "--repeats", "1"]
        if fixed is not None:
            argv += ["--native-batch-rows", str(fixed)]
        def audit(prepared, background, query, case, payload, checkpoint, *, batch_size, budget, repeats):
            self.assertEqual(batch_size, 1)
            self.assertEqual((budget, repeats), (16, 1))
            self.assertEqual(case["backend"], backend)
            self.assertTrue(case["dataset"].startswith(backend + "_synthetic_"))
            case["status"] = "completed"
            checkpoint()
        with patch.dict(sys.modules, {"torch": torch}), patch.object(sys, "argv", argv), \
             patch.object(pilot, "version", side_effect=lambda package: versions[package]), \
             patch.object(pilot, "verify_source", return_value={"commit": "a" * 40}), \
             patch.object(pilot, "execution_identity", return_value={"job_id": "stub"}), \
             patch.object(pilot, "prepare_attribution_backend", return_value=SimpleNamespace(provenance={})) as factory, \
             patch.object(pilot, "Causilo") as shared, patch.object(pilot, "Predictor"), \
             patch.object(pilot, "_verify_causilo", return_value={}), \
             patch.object(pilot, "_tabpfn_options", side_effect=lambda opts: {
                 **opts, "model_path": "/stub/approved", "checkpoint_revision": pilot.TABPFN_REVISION}) as resolve, \
             patch.object(pilot, "audit_case", side_effect=audit):
            if not cuda or wrong_version:
                with self.assertRaises(RuntimeError):
                    pilot.main()
                resolve.assert_not_called()
                factory.assert_not_called()
            else:
                pilot.main()
                self.assertEqual(factory.call_count, 1 if backend == "causilo" and fixed is None else 2)
                for call in factory.call_args_list:
                    self.assertEqual(call.args[0], backend)
                    self.assertEqual(call.kwargs["native_batch_rows"], fixed)
                self.assertEqual(shared.call_count, int(backend == "causilo" and fixed is None))
                self.assertEqual(resolve.call_count, int(backend == "tabpfn"))
        return json.loads(output.read_text())

    def test_main_selects_dynamic_backend_versions_profiles_and_both_tasks(self):
        with tempfile.TemporaryDirectory() as directory:
            for backend in ("causilo", "kumo", "tabpfn"):
                output = self.run_main_stub(directory, backend)
                self.assertEqual(output["status"], "completed")
                self.assertEqual(output["backend"], backend)
                self.assertIn(backend, output["scope"])
                self.assertEqual(output["batch_size"], 1)
                self.assertEqual((output["budget"], output["repeats"]), (16, 1))
                self.assertIn("1 repeats per task at budget 16", output["scope"])
                self.assertEqual(len(output["cases"]), 2)
                package = pilot.BACKEND_PACKAGES[backend][0]
                self.assertIn(package, output["versions"])
            self.run_main_stub(directory, "causilo", fixed=None)

    def test_invalid_workload_controls_are_rejected_before_setup(self):
        for flag, value in (("--budget", "0"), ("--budget", "-1"),
                            ("--repeats", "0"), ("--repeats", "-1")):
            with self.subTest(flag=flag, value=value), patch.object(sys, "argv", [
                    "pilot", "--output", "unused.json", flag, value]), \
                    patch.object(pilot, "verify_source") as source, \
                    patch("sys.stderr"), self.assertRaises(SystemExit) as error:
                pilot.main()
            self.assertEqual(error.exception.code, 2)
            source.assert_not_called()

    def test_audit_propagates_budget_repeat_count_and_failure_evidence(self):
        context = pd.DataFrame({"x": [0., 1.]})
        query = pd.DataFrame({"x": [2.]})
        prepared = PreparedAttributionBackend("regression", context.columns, lambda f: f.x)
        case = {"dataset": "small", "task": "regression", "backend": "tabpfn"}
        output = {"queries": [], "records": [], "method_failures": []}
        def method(scalar, background, query, method, budget, batch_size, seed, *, expected_prediction):
            self.assertEqual((budget, batch_size), (16, 1))
            if method == "shapiq":
                raise ImportError("stub unavailable")
            return np.array([1.5]), .5, 0, 0, .001
        with patch.object(pilot, "run_method", side_effect=method) as run:
            pilot.audit_case(prepared, context, query, case, output, batch_size=1, budget=16, repeats=1)
        self.assertEqual(run.call_count, 7)  # Three warmup+request pairs; one failed warmup.
        self.assertEqual(len(output["records"]), 3)
        self.assertEqual({r["repeat"] for r in output["records"]}, {0})
        self.assertEqual({r["budget"] for r in output["records"]}, {16})
        self.assertEqual(output["method_failures"][0]["budget"], 16)

    def test_tabpfn_checkpoint_resolution_occurs_only_after_runtime_checks(self):
        with tempfile.TemporaryDirectory() as directory:
            for cuda, wrong_version in ((False, False), (True, True)):
                output = self.run_main_stub(directory, "tabpfn", cuda=cuda, wrong_version=wrong_version)
                self.assertEqual(output["status"], "setup_failed")
                self.assertEqual(output["cases"], [])



if __name__ == "__main__":
    unittest.main()
