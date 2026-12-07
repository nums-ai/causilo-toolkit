"""Tiny mocked input preflight contracts; never load data or apply real limits."""

from copy import deepcopy
import importlib
import json
import os
from pathlib import Path
import resource
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch
import weakref

import pandas as pd

from tfm_toolkit.tools.interpretation.per_prediction_feature_attribution import data_preflight as preflight

ROWS = [{"dataset_name": f"dataset_{i}", "task_id_str": str(100 + i),
         "num_features": "2" if i < 18 else "11", "problem_type": "binary" if i == 0 else "regression"}
        for i in range(51)]
VERSIONS = {"openml": "0.15.1", "numpy": "2.5.5", "pandas": "2.3.3"}


class DataPreflightTests(unittest.TestCase):
    def args(self, path, *extra):
        return ["preflight", "--commit", "a" * 40, "--source-sha256", "b" * 64,
                "--execution-id", "c" * 32, "--output", str(path), *extra]

    def test_import_does_not_require_torch_or_model_runtimes(self):
        with patch.dict(sys.modules, {"torch": None, "causilo": None, "sdm": None, "tabpfn": None}):
            importlib.reload(preflight)

    def test_cpu_limits_touch_only_current_threads_and_preserve_stricter_memory_bound(self):
        existing = 8 * 1024**3
        with patch.object(preflight.sys, "platform", "linux"), \
                patch.object(preflight.os, "sched_getaffinity", return_value={4, 5, 6, 7, 8}, create=True), \
                patch.object(preflight.os, "sched_setaffinity", create=True) as affinity, \
                patch.object(preflight.os, "listdir", return_value=["100", "101"]), \
                patch.object(preflight.resource, "getrlimit", return_value=(existing, 16 * 1024**3)), \
                patch.object(preflight.resource, "setrlimit") as limit:
            bounds = preflight.apply_cpu_limits()
        self.assertEqual([call.args for call in affinity.call_args_list],
                         [(100, {4, 5, 6, 7}), (101, {4, 5, 6, 7}), (0, {4, 5, 6, 7})])
        limit.assert_called_once_with(resource.RLIMIT_AS, (existing, existing))
        self.assertEqual(bounds["cpu_affinity"], [4, 5, 6, 7])
        self.assertEqual(bounds["rlimit_as_bytes"], existing)
        self.assertEqual(bounds["requested_rlimit_as_bytes"], 48 * 1024**3)

    def test_insufficient_cpu_affinity_fails_without_applying_any_limit(self):
        with patch.object(preflight.sys, "platform", "linux"), \
                patch.object(preflight.os, "sched_getaffinity", return_value={4, 5, 6}, create=True), \
                patch.object(preflight.os, "sched_setaffinity", create=True) as affinity, \
                patch.object(preflight.resource, "setrlimit") as limit:
            with self.assertRaisesRegex(RuntimeError, "four allocated"):
                preflight.apply_cpu_limits()
        affinity.assert_not_called(); limit.assert_not_called()

    def test_cache_cannot_write_raw_inputs_to_result_mount(self):
        with patch.dict(os.environ, {"TMPDIR": "/scratch/temporary", "NUMS_RESULT_DIR": "/results"}, clear=True):
            self.assertEqual(preflight.cache_directory(), Path("/scratch/temporary/attribution-openml-preflight"))
            with self.assertRaisesRegex(ValueError, "persistent result mount"):
                preflight.cache_directory("/results/raw-inputs")
        with patch.dict(os.environ, {}, clear=True), self.assertRaisesRegex(RuntimeError, "TMPDIR"):
            preflight.cache_directory()

    def test_selected_input_success_and_exact_failure_preserve_all51_cells_without_raw_values(self):
        events, snapshots, references = [], [], []
        def source(*args):
            events.append("source"); return {"commit": "a" * 40}
        def identity(*args):
            events.append("identity"); return {"execution_target": "studio", "request_id": "c" * 32}
        def manifest(*args):
            events.append("manifest"); return deepcopy(ROWS)
        def limits():
            events.append("limits"); return {"cpu_affinity": [0, 1, 2, 3], "rlimit_as_bytes": 48 * 1024**3}
        def loader(row, *, cache_directory):
            events.append("load:" + row["dataset_name"])
            self.assertIn("limits", events)
            self.assertEqual(cache_directory, Path("/scratch/cache"))
            if row["dataset_name"] == "dataset_1":
                raise ValueError("official split mismatch")
            train = pd.DataFrame({"numeric": [9876.54321, 1.], "category": pd.Categorical(["raw-a", "raw-b"])})
            labels = pd.Series(["sensitive-label-a", "sensitive-label-b"])
            donors, queries = train.iloc[[0]], train.iloc[[1]]
            references.extend(weakref.ref(frame) for frame in (train, labels, donors, queries))
            return train, labels, donors, queries, {"dataset": row["dataset_name"], "split_sha256": "split",
                "donor_indices": [0], "query_indices": [1], "repeat": 0, "fold": 0, "license": "metadata-license"}
        real_save = preflight.save
        def save(path, payload):
            snapshots.append(deepcopy(payload))
            real_save(path, payload)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "preflight.json"
            with patch.object(sys, "argv", self.args(path, "--dataset", "dataset_0", "--dataset", "dataset_1", "--cache", "/scratch/cache")), \
                    patch.object(preflight, "verify_source", side_effect=source), \
                    patch.object(preflight, "execution_identity", side_effect=identity), \
                    patch.object(preflight, "version", side_effect=lambda name: VERSIONS[name]), \
                    patch.object(preflight, "manifest", side_effect=manifest), \
                    patch.object(preflight, "apply_cpu_limits", side_effect=limits), \
                    patch.object(preflight, "load_task", side_effect=loader), patch.object(preflight, "save", side_effect=save):
                with self.assertRaises(SystemExit) as error:
                    preflight.main()
            self.assertEqual(error.exception.code, 1)
            payload = json.loads(path.read_text())
            self.assertEqual(len(payload["coverage"]), 51)
            first, second = payload["coverage"][:2]
            self.assertEqual(first["status"], "completed")
            self.assertEqual(first["train_shape"], [2, 2])
            self.assertEqual(first["label_counts"]["class_counts_without_labels"], [1, 1])
            self.assertEqual(first["donor_dtypes"], first["query_dtypes"])
            self.assertEqual(first["data"]["split_sha256"], "split")
            self.assertEqual(second["status"], "failed")
            self.assertEqual(second["reason"], "ValueError: official split mismatch")
            self.assertEqual(sum(c["status"] == "not_selected" for c in payload["coverage"]), 49)
            self.assertEqual(payload["requested_gpu_count"], 0)
            self.assertEqual(payload["acceptance"], "not_assessed_no_models_or_explanations")
            self.assertEqual(payload["versions"]["openml"], "0.15.1")
            self.assertEqual(payload["selected_tasks_completed"], 1)
            self.assertTrue(any(p["coverage"][0]["status"] == "started" for p in snapshots))
            self.assertTrue(any(p["coverage"][1]["status"] == "started" for p in snapshots))
            self.assertFalse(path.with_suffix(".json.tmp").exists())
            serialized = path.read_text()
            for raw in ("9876.54321", "raw-a", "raw-b", "sensitive-label-a", "sensitive-label-b"):
                self.assertNotIn(raw, serialized)
        self.assertLess(events.index("source"), events.index("manifest"))
        self.assertLess(events.index("identity"), events.index("manifest"))
        self.assertTrue(all(reference() is None for reference in references))

    def test_default_selects_all51_and_limit_setup_failure_stops_before_data(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "preflight.json"
            with patch.object(sys, "argv", self.args(path, "--cache", "/scratch/cache")), \
                    patch.object(preflight, "verify_source", return_value={}), \
                    patch.object(preflight, "execution_identity", return_value={"execution_target": "studio"}), \
                    patch.object(preflight, "version", side_effect=lambda name: VERSIONS[name]), \
                    patch.object(preflight, "manifest", return_value=deepcopy(ROWS)), \
                    patch.object(preflight, "apply_cpu_limits", side_effect=RuntimeError("CPU profile unavailable")), \
                    patch.object(preflight, "load_task") as loader:
                with self.assertRaises(SystemExit) as error:
                    preflight.main()
            self.assertEqual(error.exception.code, 1)
            loader.assert_not_called()
            payload = json.loads(path.read_text())
            self.assertEqual(payload["selected_tasks"], 51)
            self.assertEqual(sum(c["status"] == "not_run" for c in payload["coverage"]), 51)
            self.assertEqual(payload["reason"], "RuntimeError: CPU profile unavailable")

    def test_invalid_receipt_or_openml_version_stops_before_manifest_or_data_download(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "preflight.json"
            invalid = self.args(path); invalid[invalid.index("--execution-id") + 1] = "invalid"
            with patch.object(sys, "argv", invalid), patch.object(preflight, "manifest") as manifest, patch("sys.stderr"):
                with self.assertRaises(SystemExit):
                    preflight.main()
                manifest.assert_not_called()
            with patch.object(sys, "argv", self.args(path)), patch.object(preflight, "verify_source", return_value={}), \
                    patch.object(preflight, "execution_identity", return_value={}), \
                    patch.object(preflight, "version", return_value="wrong"), patch.object(preflight, "manifest") as manifest:
                with self.assertRaisesRegex(RuntimeError, "openml==0.15.1"):
                    preflight.main()
                manifest.assert_not_called()
            self.assertFalse(path.exists())

    def test_regression_summary_does_not_emit_target_values(self):
        frame = pd.DataFrame({"x": [1., 2.]})
        labels = pd.Series([5432.125, 6543.25])
        with patch.object(labels, "value_counts", side_effect=AssertionError("continuous targets must not be counted by value")):
            summary = preflight.input_summary(frame, labels, frame.iloc[[0]], frame.iloc[[1]], "regression")
        self.assertEqual(summary["label_counts"], {"rows": 2, "missing": 0, "non_missing": 2, "unique_non_missing": 2})
        self.assertNotIn("5432.125", json.dumps(summary))
    def test_classification_count_metadata_is_bounded_and_contains_no_label_values(self):
        labels = pd.Series([f"class-secret-{i}" for i in range(preflight.CLASS_COUNT_LIMIT + 1)])
        frame = pd.DataFrame({"x": range(len(labels))})
        summary = preflight.input_summary(frame, labels, frame.iloc[[0]], frame.iloc[[1]], "multiclass")
        counts = summary["label_counts"]
        self.assertEqual(len(counts["class_counts_without_labels"]), preflight.CLASS_COUNT_LIMIT)
        self.assertTrue(counts["class_counts_truncated"])
        self.assertEqual(counts["unique_non_missing"], preflight.CLASS_COUNT_LIMIT + 1)
        self.assertNotIn("class-secret", json.dumps(summary))


if __name__ == "__main__":
    unittest.main()
