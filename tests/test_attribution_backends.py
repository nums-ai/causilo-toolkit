"""Offline scalar-output contracts; no optional model runtimes are imported."""

import sys
import unittest
import hashlib
import io
import json
from pathlib import Path
import tempfile
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from tfm_toolkit.backends.attribution import prepare_attribution_backend
from tfm_toolkit.backends.attribution import _hub_metadata, _verify_causilo, _verify_tabpfn, _verify_kumo


class Estimator:
    instances = []

    def __init__(self, **options):
        self.options = options
        self.classes_ = np.array(["no", "yes"])
        self.instances.append(self)

    def fit(self, features, labels):
        self.features, self.labels = features.copy(), labels.copy()

    def get_params(self, deep=False):
        return {"n_estimators": "auto", **self.options}

    def predict(self, queries):
        if not pd.api.types.is_numeric_dtype(self.labels.dtype):
            # Deliberately use a non-argmax decision rule, as a calibrated
            # classifier can. The class probability must follow this label.
            return np.array(["yes"] * len(queries))
        return queries["x"].to_numpy() * 2

    def predict_proba(self, queries):
        p = np.where(queries["x"].to_numpy() > 0, .3, .1)
        return np.column_stack([1 - p, p])


class AttributionBackendTests(unittest.TestCase):
    def setUp(self):
        self.features = pd.DataFrame({"x": [-1., 1.], "category": ["a", "b"]})
        self.labels = pd.Series([0., 2.])
        self.module = SimpleNamespace(CausiloClassifier=Estimator, CausiloRegressor=Estimator,
                                      TabPFNClassifier=Estimator, TabPFNRegressor=Estimator)
        Estimator.instances.clear()

    def factory(self, name="causilo", task="regression", labels=None, **options):
        with patch("tfm_toolkit.backends.attribution.metadata.version",
                   return_value="1.5.1" if name == "causilo" else "10.3.0"), \
                patch("tfm_toolkit.backends.attribution._verify_causilo", return_value={}), \
                patch("tfm_toolkit.backends.attribution._verify_tabpfn", return_value={
                    "checkpoint_revision": options.get("checkpoint_revision")}), \
                patch.dict(sys.modules, {name: self.module}):
            return prepare_attribution_backend(name, task, self.features,
                                               self.labels if labels is None else labels,
                                               device="cpu", seed=17, **options)

    def test_regression_reuses_model_and_preserves_duplicate_indices_and_columns(self):
        model = self.factory()
        queries = self.features.iloc[[1, 0, 1]][["category", "x"]].set_axis([8, 3, 8])
        scalar = model.scalar_for(queries.iloc[[0]])
        result = scalar(queries)
        self.assertEqual(result.tolist(), [2, -2, 2])
        self.assertEqual(result.index.tolist(), [8, 3, 8])
        self.assertEqual(len(Estimator.instances), 1)
        self.assertEqual(Estimator.instances[0].options,
                         {"device": "cpu", "random_state": 17, "model_version": "1.5"})

    def test_class_binding_uses_backend_decision_and_stays_fixed_across_masks(self):
        model = self.factory(task="classification", labels=pd.Series(["no", "yes"]))
        scalar = model.scalar_for(self.features.iloc[[1]])
        self.assertEqual(scalar.class_index, 1)
        self.assertEqual(scalar.class_label, "yes")
        self.assertEqual(scalar(self.features).tolist(), [.1, .3])
        self.assertEqual(model.requests, 3)  # class probability + decision + masked batch
        self.assertEqual(model.scored_rows, 4)
        with self.assertRaisesRegex(ValueError, "scalar_for"):
            model.predict(self.features)

    def test_tabpfn_requires_explicit_checkpoint_identity_and_forwards_cache_mode(self):
        with self.assertRaisesRegex(ValueError, "checkpoint_revision"):
            self.factory("tabpfn")
        revision = "a" * 40
        model = self.factory("tabpfn", model_path="/approved/tabpfn-3.5.ckpt",
                             checkpoint_revision=revision, fit_mode="fit_with_cache")
        self.assertEqual(model.provenance["checkpoint_revision"], revision)
        self.assertEqual(Estimator.instances[-1].options["fit_mode"], "fit_with_cache")
        self.assertNotIn("checkpoint_revision", Estimator.instances[-1].options)
        self.assertEqual(model.provenance["effective_options"]["fit_mode"], "fit_with_cache")
        self.assertEqual(model.provenance["effective_options"]["n_estimators"], "auto")

    def test_output_shape_finiteness_and_index_are_checked(self):
        model = self.factory()
        for output in ([np.nan, 1], [1], [[1], [2]], pd.Series([1, 2], index=[8, 9])):
            with self.subTest(output=output):
                model._predict = lambda q: output
                with self.assertRaises(ValueError):
                    model.predict(self.features)

    def test_probabilities_are_checked_before_binding(self):
        model = self.factory(task="classification", labels=pd.Series(["no", "yes"]))
        for output in ([[.2, .2]], [[np.nan, 1]], [[-.1, 1.1]], [[1]]):
            model._predict = lambda q: output
            with self.subTest(output=output), self.assertRaises(ValueError):
                model.scalar_for(self.features.iloc[[0]])

    def test_input_failure_cases_and_exact_version_pin(self):
        model = self.factory()
        with self.assertRaisesRegex(ValueError, "original context"):
            model.predict(self.features.drop(columns="x"))
        with self.assertRaisesRegex(ValueError, "one unmodified"):
            model.scalar_for(self.features)
        with self.assertRaisesRegex(ValueError, "same index"):
            self.factory(labels=self.labels.set_axis([9, 8]))
        with patch("tfm_toolkit.backends.attribution.metadata.version", return_value="0.0"):
            with self.assertRaisesRegex(ValueError, "requires causilo==1.5.1"):
                prepare_attribution_backend("causilo", "regression", self.features, self.labels)

    def test_empty_predictions_do_not_invoke_backend(self):
        model = self.factory()
        model._predict = lambda q: self.fail("empty backend invocation")
        result = model.predict(self.features.iloc[:0])
        self.assertEqual(len(result), 0)
        self.assertEqual(model.requests, 0)

    def test_kumo_freezes_semantics_target_codes_and_quantile_selection(self):
        inferred, converted = [], []

        class Tensor:
            @classmethod
            def from_pandas(cls, frame, stypes, device):
                converted.append((frame.copy(), dict(stypes)))
                return frame.copy()

        class Kumo:
            def __init__(self, **options):
                self.options = options

            def eval(self):
                return self

            def fit(self, *, x, y, **options):
                self.target = y

            def predict(self, x):
                if self.options["task"] == "classification":
                    frame = pd.DataFrame({"1": [.8] * len(x), "0": [.2] * len(x)})
                else:
                    frame = pd.DataFrame({"q500": [3.] * len(x)})
                return SimpleNamespace(to_pandas=lambda: frame)

        def infer(frame):
            inferred.append(frame.copy())
            return {"feature_0": "numerical", "feature_1": "categorical"}

        torch = SimpleNamespace(inference_mode=nullcontext,
                                Generator=lambda **k: SimpleNamespace(manual_seed=lambda seed: seed))
        sdm = SimpleNamespace(TableTensor=Tensor, infer_stypes=infer,
                              models=SimpleNamespace(KumoTabular=Kumo))
        with patch("tfm_toolkit.backends.attribution.metadata.version", return_value="0.3.0"), \
                patch("tfm_toolkit.backends.attribution._verify_kumo", return_value={
                    "checkpoint_verification": "local_sha256_matches_immutable_hub_metadata"}), \
                patch.dict(sys.modules, {"sdm": sdm, "torch": torch}):
            model = prepare_attribution_backend("kumo", "classification", self.features,
                                                pd.Series(["a", "z"]), device="cpu")
            scalar = model.scalar_for(self.features.iloc[[0]])
            self.assertEqual(scalar.class_label, "z")
            self.assertEqual(scalar(self.features).tolist(), [.8, .8])
            self.assertEqual(len(inferred), 1)
            self.assertEqual(converted[-1][1], converted[-2][1])
            reg = prepare_attribution_backend("kumo", "regression", self.features,
                                              self.labels, device="cpu")
            self.assertEqual(reg.predict(self.features).tolist(), [3., 3.])
            self.assertEqual(reg.provenance["effective_options"]["size"], "large")
            self.assertIn("local_sha256", reg.provenance["checkpoint_verification"])


class CheckpointValidationTests(unittest.TestCase):
    revision = "a" * 40

    @staticmethod
    def entry(name, content):
        return {"rfilename": name, "size": len(content),
                "lfs": {"sha256": hashlib.sha256(content).hexdigest()}}

    def test_tabpfn_hashes_real_local_files_and_rejects_same_size_tampering(self):
        weights = b"small fake multitask checkpoint"
        record = {"sha": self.revision, "siblings": [
            self.entry("tabpfn-v3.5-20260909.safetensors", weights)]}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "renamed.safetensors"
            path.write_bytes(weights)
            with patch("tfm_toolkit.backends.attribution._hub_metadata", return_value=record):
                verified = _verify_tabpfn(path, self.revision)
                self.assertEqual(verified["checkpoint_files"][0]["sha256"],
                                 hashlib.sha256(weights).hexdigest())
                self.assertEqual(verified["model_version"], "3.5")
                path.write_bytes(b"X" + weights[1:])
                with self.assertRaisesRegex(ValueError, "SHA256/size"):
                    _verify_tabpfn(path, self.revision)

    def test_tabpfn_old_task_specific_or_fast_files_cannot_claim_35(self):
        weights = b"wrong model"
        for filename in ("tabpfn-v3-classifier.ckpt", "tabpfn-v3-regressor.ckpt",
                         "tabpfn-v3.5-fast-20260909.safetensors"):
            record = {"sha": self.revision, "siblings": [self.entry(filename, weights)]}
            with patch("tfm_toolkit.backends.attribution._hub_metadata", return_value=record):
                with self.subTest(filename=filename), self.assertRaisesRegex(ValueError, "no qualifying"):
                    _verify_tabpfn("irrelevant-path", self.revision)

    def test_causilo_validates_architecture_task_weights_and_config_bytes(self):
        weights = b"small fake Causilo regressor"
        config = json.dumps({"architecture": "causilo-v1.5", "task": "regression"}).encode()
        record = {"sha": self.revision, "siblings": [self.entry("regressor/model.safetensors", weights)]}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "model.safetensors").write_bytes(weights)
            (root / "config.json").write_bytes(config)
            with patch("tfm_toolkit.backends.attribution._hub_metadata", return_value=record), \
                    patch("tfm_toolkit.backends.attribution.urlopen", side_effect=lambda *a, **k: io.BytesIO(config)):
                verified = _verify_causilo("regression", root, self.revision)
                self.assertEqual(len(verified["checkpoint_files"]), 2)
                self.assertEqual(verified["checkpoint_revision"], self.revision)
                with self.assertRaisesRegex(ValueError, "architecture/task"):
                    _verify_causilo("classification", root, self.revision)
                (root / "config.json").write_text(json.dumps({"architecture": "causilo-v1.0", "task": "regression"}))
                with self.assertRaisesRegex(ValueError, "architecture/task"):
                    _verify_causilo("regression", root, self.revision)
                (root / "config.json").write_bytes(config + b"\n")
                with self.assertRaisesRegex(ValueError, "config SHA256"):
                    _verify_causilo("regression", root, self.revision)
                (root / "config.json").write_bytes(config)
                (root / "model.safetensors").write_bytes(b"X" + weights[1:])
                with self.assertRaisesRegex(ValueError, "checkpoint SHA256"):
                    _verify_causilo("regression", root, self.revision)

    def test_default_causilo_verifies_fitted_cache_without_model_download(self):
        weights = b"cached model"
        config = json.dumps({"architecture": "causilo-v1.5", "task": "regression"}).encode()
        record = {"sha": self.revision, "siblings": [self.entry("regressor/model.safetensors", weights)]}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "model.safetensors").write_bytes(weights)
            (root / "config.json").write_bytes(config)
            hub = SimpleNamespace(try_to_load_from_cache=lambda *a, **k: str(root / "model.safetensors"))
            with patch.dict(sys.modules, {"huggingface_hub": hub}), \
                    patch("tfm_toolkit.backends.attribution._hub_metadata", return_value=record), \
                    patch("tfm_toolkit.backends.attribution.urlopen", side_effect=lambda *a, **k: io.BytesIO(config)):
                result = _verify_causilo("regression", revision=self.revision)
                self.assertEqual(result["checkpoint_files"][0]["sha256"], hashlib.sha256(weights).hexdigest())

    def test_metadata_failures_do_not_accept_guessed_hashes(self):
        _hub_metadata.cache_clear()
        with patch("tfm_toolkit.backends.attribution.urlopen", side_effect=OSError("offline")):
            with self.assertRaisesRegex(RuntimeError, "setup blocked: metadata lookup"):
                _hub_metadata("test/repo", self.revision)
        with patch("tfm_toolkit.backends.attribution.urlopen",
                   side_effect=lambda *a, **k: io.BytesIO(json.dumps({"sha": "b" * 40, "siblings": []}).encode())):
            with self.assertRaisesRegex(ValueError, "requested immutable revision"):
                _hub_metadata("test/repo", self.revision)

    def test_kumo_checks_actual_tag_cached_bytes_against_immutable_revision(self):
        weights = b"fake small Kumo regressor"
        record = {"siblings": [self.entry("small/regressor.pt", weights)]}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "regressor.pt"
            path.write_bytes(weights)
            hub = SimpleNamespace(try_to_load_from_cache=lambda *a, **k: str(path))
            with patch.dict(sys.modules, {"huggingface_hub": hub}), \
                    patch("tfm_toolkit.backends.attribution._hub_metadata", return_value=record):
                result = _verify_kumo("regression", "small")
                self.assertEqual(result["checkpoint_files"][0]["sha256"], hashlib.sha256(weights).hexdigest())
                with self.assertRaisesRegex(ValueError, "size/task"):
                    _verify_kumo("classification", "small")
                path.write_bytes(b"X" + weights[1:])
                with self.assertRaisesRegex(ValueError, "SHA256"):
                    _verify_kumo("regression", "small")


if __name__ == "__main__":
    unittest.main()
