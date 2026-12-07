import hashlib
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from tfm_toolkit.backends.tabpfn import TabPFN


class TabPFNTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "tabpfn-v3.5-20260909.safetensors"
        self.path.write_bytes(b"checkpoint-contract-fixture")
        self.checksum = hashlib.sha256(self.path.read_bytes()).hexdigest()
        self.X = pd.DataFrame({"x": [0., 1., 2.]})
        self.y = pd.Series([0., 1., 2.])
        self.queries = pd.DataFrame({"x": [1., 0.]}, index=[7, 7])

    def backend(self, task, **options):
        return TabPFN(task, checkpoint_path=self.path, checkpoint_sha256=self.checksum, **options)

    def test_regression_mean_and_context_independence(self):
        created = []
        class Regressor:
            def __init__(self, **options):
                self.options = options
                created.append(self)
            def fit(self, X, y):
                self.mean = y.mean()
            def predict(self, X, *, output_type):
                assert output_type == "mean"
                return np.full(len(X), self.mean)
        with patch("tfm_toolkit.backends.tabpfn.version", return_value="10.3.0"), patch.dict(sys.modules,
                {"tabpfn": SimpleNamespace(TabPFNClassifier=None, TabPFNRegressor=Regressor)}):
            backend = self.backend("regression")
            first = backend.prepare(self.X, self.y)
            second = backend.prepare(self.X, self.y + 10)
            self.assertEqual(first(self.queries).tolist(), [1., 1.])
            self.assertEqual(second(self.queries).tolist(), [11., 11.])
        self.assertEqual(len(created), 2)
        self.assertFalse(created[0].options["auto_scale_n_estimators"])
        self.assertEqual(created[0].options["fit_mode"], "fit_with_cache")
        self.assertEqual(created[0].options["n_preprocessing_jobs"], 1)

    def test_probability_class_order_float32_and_serial_refit_guard(self):
        class Classifier:
            def __init__(self, **options):
                self.classes_ = np.array(["z", "a"])
            def fit(self, X, y):
                pass
            def predict_proba(self, X):
                return np.tile(np.array([.2, .8], dtype=np.float32), (len(X), 1))
            def predict(self, X):
                return np.array(["a"] * len(X))
        with patch("tfm_toolkit.backends.tabpfn.version", return_value="10.3.0"), patch.dict(sys.modules,
                {"tabpfn": SimpleNamespace(TabPFNClassifier=Classifier, TabPFNRegressor=None)}):
            backend = self.backend("classification", reuse_model=True)
            labels = pd.Series(["a", "z", "a"])
            first = backend.prepare_proba(self.X, labels)
            frame = first(self.queries)
            self.assertEqual(frame.columns.tolist(), ["z", "a"])
            self.assertEqual(frame.index.tolist(), [7, 7])
            backend.prepare(self.X, labels)
            with self.assertRaisesRegex(RuntimeError, "replaced"):
                first(self.queries)

    def test_wrong_checkpoint_and_runtime_fail_before_model_construction(self):
        backend = TabPFN("regression", checkpoint_path=self.path, checkpoint_sha256="0" * 64)
        with patch("tfm_toolkit.backends.tabpfn.version", return_value="10.3.0"):
            with self.assertRaisesRegex(ValueError, "SHA256"):
                backend.prepare(self.X, self.y)
        with patch("tfm_toolkit.backends.tabpfn.version", return_value="10.2.0"):
            with self.assertRaisesRegex(RuntimeError, "10.3.0"):
                self.backend("regression").prepare(self.X, self.y)
        with self.assertRaisesRegex(ValueError, "existing approved"):
            TabPFN("regression", checkpoint_path=self.path.with_name("absent.safetensors"), checkpoint_sha256=self.checksum)


if __name__ == "__main__":
    unittest.main()
