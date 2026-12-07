"""Offline scalar-output contracts; no optional model runtimes are imported."""

import errno
import gc
import os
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

from tfm_toolkit.backends.attribution import prepare_attribution_backend, PreparedAttributionBackend
from tfm_toolkit.backends.attribution import _hub_metadata, _verify_causilo, _verify_tabpfn, _verify_kumo, _stage_tabpfn_paths, _kumo_feature_observer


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
                    "checkpoint_revision": options.get("checkpoint_revision"), "checkpoint_files": []}), \
                patch("tfm_toolkit.backends.attribution._stage_tabpfn_paths",
                      return_value=(options.get("model_path"), None, [])), \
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

    def test_factory_intercepts_native_dispatch_option(self):
        for rows in (None, 3):
            model = self.factory(native_batch_rows=rows)
            self.assertEqual(model.native_batch_rows, rows)
            self.assertNotIn("native_batch_rows", Estimator.instances[-1].options)
            self.assertNotIn("native_batch_rows", model.provenance["effective_options"])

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
        inferred, converted, created = [], [], []

        class Tensor:
            @classmethod
            def from_pandas(cls, frame, stypes, device):
                converted.append((frame.copy(), dict(stypes)))
                return frame.copy()

        class Kumo:
            def __init__(self, **options):
                if "native_batch_rows" in options:
                    raise AssertionError("dispatch option leaked into Kumo constructor")
                self.options = options
                created.append(self)

            def eval(self):
                return self

            def fit(self, *, x, y, **options):
                self.target = y
                self.fit_options = options
                callbacks = options["callbacks"]
                self.asserted_identity = []
                for columns in (["feature_0", "feature_1__count"], ["feature_1", "feature_0__count"]):
                    context = SimpleNamespace(column_names=columns)
                    returned = callbacks[0].on_context_preprocessing_end(self, context, y, None, None)
                    self.asserted_identity.append(returned[0] is context and returned[1] is y)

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
                              models=SimpleNamespace(KumoTabular=Kumo, Callback=type("Callback", (), {"requires_grad": False})))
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
                                              self.labels, device="cpu", native_batch_rows=3)
            self.assertEqual(reg.predict(self.features).tolist(), [3., 3.])
            self.assertEqual(reg.native_batch_rows, 3)
            self.assertEqual((reg.requests, reg.scored_rows), (1, 3))
            self.assertEqual(reg.provenance["effective_options"]["size"], "large")
            self.assertEqual(created[-1].options, {"task": "regression", "device": "cpu"})
            self.assertEqual(created[-1].fit_options["num_estimators"], 8)
            self.assertEqual(created[-1].fit_options["generator"], 42)
            self.assertEqual(len(created[-1].fit_options["callbacks"]), 1)
            self.assertEqual(created[-1].asserted_identity, [True, True])
            footprint = reg.provenance["kumo_feature_preprocessing"]
            self.assertEqual(footprint["member_count"], 2)
            self.assertEqual(footprint["members"][0]["column_names"], ["feature_0", "feature_1__count"])
            self.assertEqual(footprint["original_features"][0]["direct_member_indices"], [0])
            self.assertEqual(footprint["original_features"][0]["count_member_indices"], [1])
            self.assertEqual(footprint["original_features"][1]["any_member_indices"], [0, 1])
            self.assertIn("local_sha256", reg.provenance["checkpoint_verification"])


class KumoFeatureObservationTests(unittest.TestCase):
    def test_callback_is_identity_and_maps_only_exact_direct_and_count_names(self):
        class Callback:
            requires_grad = False
        callback, observation = _kumo_feature_observer(Callback, ["original", 99, "unused"])
        self.assertIsInstance(callback, Callback)
        self.assertFalse(callback.requires_grad)
        y, context_only, related, model = object(), object(), object(), object()
        first = SimpleNamespace(column_names=("feature_1__count", "feature_0", "other", "feature_10"))
        returned = callback.on_context_preprocessing_end(model, first, y, context_only, related)
        self.assertTrue(all(actual is expected for actual, expected in
                            zip(returned, (first, y, context_only, related))))
        second = SimpleNamespace(column_names=["feature_1", "feature_0__count", "feature_1__count"])
        self.assertIs(callback.on_context_preprocessing_end(model, second, y, None, None)[0], second)
        self.assertEqual(observation["member_count"], 2)
        self.assertEqual(observation["members"][0]["column_names"], list(first.column_names))
        self.assertEqual(observation["members"][0]["unmapped_column_names"], ["other", "feature_10"])
        feature0, feature1, unused = observation["original_features"]
        self.assertEqual(feature0["direct_member_indices"], [0])
        self.assertEqual(feature0["count_member_indices"], [1])
        self.assertEqual(feature1["original_column"], 99)
        self.assertEqual(feature1["direct_member_indices"], [1])
        self.assertEqual(feature1["count_member_indices"], [0, 1])
        self.assertEqual(feature1["any_member_indices"], [0, 1])
        self.assertEqual(unused["any_member_indices"], [])
        self.assertIn("No feature elimination or certified-null-player claim", observation["interpretation"])

    def test_footprints_are_snapshots_and_missing_callbacks_do_not_imply_members(self):
        callback, observation = _kumo_feature_observer(object, ["x"])
        self.assertEqual(observation["member_count"], 0)
        self.assertEqual(observation["members"], [])
        columns = ["feature_0"]
        tensor = SimpleNamespace(column_names=columns)
        callback.on_context_preprocessing_end(None, tensor, None, None, None)
        columns.clear()
        self.assertEqual(observation["members"][0]["column_names"], ["feature_0"])
        self.assertEqual(observation["original_features"][0]["any_member_indices"], [0])


class FixedNativeBatchTests(unittest.TestCase):
    def setUp(self):
        self.queries = pd.DataFrame({"x": [1., 2., 3., 4., 5.],
            "category": pd.Categorical(["a", "b", "a", "b", "a"], categories=["a", "b", "unused"])},
            index=[9, 2, 9, 7, 8])

    def test_fixed_shape_preserves_schema_index_and_counts_padding(self):
        native_inputs = []
        def predict(frame):
            native_inputs.append(frame.copy())
            self.assertTrue(frame.dtypes.equals(self.queries.dtypes))
            self.assertTrue(frame.index.equals(pd.RangeIndex(3)))
            return pd.Series(frame.x + len(frame) / 100, index=frame.index)
        model = PreparedAttributionBackend("regression", self.queries.columns, predict, native_batch_rows=3)
        values = model.predict(self.queries)
        self.assertTrue(values.index.equals(self.queries.index))
        np.testing.assert_allclose(values, self.queries.x + .03)
        self.assertEqual(native_inputs[-1].x.tolist(), [4., 5., 5.])
        self.assertEqual((model.requests, model.scored_rows), (2, 6))
        scalar = model.scalar_for(self.queries.iloc[[0]])
        self.assertAlmostEqual(float(scalar(self.queries.iloc[[0]]).iloc[0]), 1.03)
        self.assertEqual((model.requests, model.scored_rows), (3, 9))
        mode = model.provenance["execution_mode"]
        self.assertEqual(mode["dispatch"], "fixed_native_batch")
        self.assertEqual(mode["native_batch_rows"], 3)
        self.assertEqual(mode["padding"], "repeat_last_row")
        self.assertIn("equivalence_to_native_M1_not_claimed", mode["prediction_identity"])

    def test_class_probability_and_label_binding_share_fixed_shape(self):
        for pandas_output in (False, True):
            seen = []
            def probabilities(frame):
                seen.append(("probability", len(frame)))
                p = .8 if len(frame) == 4 else .2
                array = np.tile([1 - p, p], (len(frame), 1))
                return pd.DataFrame(array, index=frame.index, columns=["no", "yes"]) if pandas_output else array
            def labels(frame):
                seen.append(("label", len(frame)))
                result = np.array(["yes" if len(frame) == 4 else "no"] * len(frame))
                return pd.Series(result, index=frame.index) if pandas_output else result
            model = PreparedAttributionBackend("classification", self.queries.columns, probabilities,
                classes=["no", "yes"], predict_label=labels, native_batch_rows=4)
            scalar = model.scalar_for(self.queries.iloc[[0]])
            self.assertEqual((scalar.class_index, scalar.class_label), (1, "yes"))
            result = scalar(self.queries)
            self.assertTrue(result.index.equals(self.queries.index))
            np.testing.assert_allclose(result, .8)
            self.assertEqual(seen, [("probability", 4), ("label", 4), ("probability", 4), ("probability", 4)])
            self.assertEqual((model.requests, model.scored_rows), (4, 16))
            self.assertEqual(len(scalar(self.queries.iloc[:0])), 0)
            self.assertEqual((model.requests, model.scored_rows), (4, 16))

    def test_native_output_length_and_index_are_validated_before_trimming(self):
        for output in (np.array([1.]), np.array(1.), np.zeros((3, 1, 1)),
                       pd.Series([1., 2., 3.], index=[1, 2, 3]),
                       pd.DataFrame({"p": [1., 2., 3.]}, index=[1, 2, 3])):
            model = PreparedAttributionBackend("regression", self.queries.columns,
                lambda frame: output, native_batch_rows=3)
            with self.subTest(output=output), self.assertRaisesRegex(ValueError, "Native backend output"):
                model.predict(self.queries.iloc[[0]])
            self.assertEqual((model.requests, model.scored_rows), (1, 3))

    def test_empty_fixed_regression_and_none_native_dispatch(self):
        calls = []
        def predict(frame):
            calls.append(len(frame))
            return frame.x.to_numpy() + len(frame) / 100
        fixed = PreparedAttributionBackend("regression", self.queries.columns, predict, native_batch_rows=3)
        self.assertTrue(fixed.predict(self.queries.iloc[:0]).empty)
        self.assertEqual((fixed.requests, fixed.scored_rows), (0, 0))
        self.assertEqual(calls, [])
        native = PreparedAttributionBackend("regression", self.queries.columns, predict)
        np.testing.assert_allclose(native.predict(self.queries), self.queries.x + .05)
        self.assertEqual((native.requests, native.scored_rows), (1, 5))
        self.assertEqual(native.provenance["execution_mode"]["dispatch"], "native")

    def test_invalid_native_batch_rows_rejected_before_runtime_import(self):
        for value in (0, -1, True, False, 1.5, "3"):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "positive integer"):
                prepare_attribution_backend("causilo", "regression", self.queries,
                    pd.Series(np.arange(5.), index=self.queries.index), native_batch_rows=value)



class TabPFNPathStagingTests(unittest.TestCase):
    def record(self, path):
        path = path.resolve()
        return {"path": str(path), "repository_file": "tabpfn-v3.5-20260909.safetensors",
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "bytes": path.stat().st_size}

    def test_regular_safetensors_path_is_unchanged_without_temporary_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.safetensors"
            path.write_bytes(b"tiny fake verified checkpoint")
            actual, owner, records = _stage_tabpfn_paths(path, [self.record(path)])
            self.assertEqual(actual, path)
            self.assertIsNone(owner)
            self.assertEqual(records[0]["method"], "unchanged")

    def test_snapshot_symlink_extension_loss_is_fixed_by_regular_hardlink(self):
        with tempfile.TemporaryDirectory() as directory:
            blob = Path(directory) / "extensionlessblob"
            blob.write_bytes(b"tiny fake verified checkpoint")
            snapshot = Path(directory) / "model.safetensors"
            snapshot.symlink_to(blob)
            self.assertEqual(snapshot.resolve().suffix, "")  # Pinned SDK resolves before dispatch.
            actual, owner, records = _stage_tabpfn_paths(str(snapshot), [self.record(snapshot)])
            try:
                self.assertEqual(Path(actual).resolve().suffix, ".safetensors")
                self.assertEqual(Path(actual).name, "tabpfn-v3.5-20260909.safetensors")
                self.assertEqual(Path(actual).parent.name, "0")
                self.assertFalse(Path(actual).is_symlink())
                self.assertEqual(os.stat(actual).st_ino, blob.stat().st_ino)
                self.assertEqual(Path(actual).read_bytes(), blob.read_bytes())
                self.assertEqual(records[0]["method"], "hardlink")
                self.assertEqual(records[0]["configured_path"], str(snapshot))
                self.assertEqual(records[0]["sha256"], hashlib.sha256(blob.read_bytes()).hexdigest())
            finally:
                owner.cleanup()
            self.assertFalse(Path(actual).exists())

    def test_cross_filesystem_copy_and_error_cleanup(self):
        with tempfile.TemporaryDirectory() as directory:
            blob = Path(directory) / "blob"
            blob.write_bytes(b"tiny fake verified checkpoint")
            record = self.record(blob)
            with patch("tfm_toolkit.backends.attribution.os.link", side_effect=OSError(errno.EXDEV, "cross device")):
                actual, owner, records = _stage_tabpfn_paths(blob, [record])
            try:
                self.assertEqual(records[0]["method"], "copy_cross_filesystem")
                self.assertEqual(Path(actual).read_bytes(), blob.read_bytes())
                self.assertNotEqual(os.stat(actual).st_ino, blob.stat().st_ino)
            finally:
                owner.cleanup()
            created = []
            def temporary(**kwargs):
                owner = tempfile.TemporaryDirectory(**kwargs)
                created.append(Path(owner.name))
                return owner
            with patch("tfm_toolkit.backends.attribution.TemporaryDirectory", side_effect=temporary), \
                 patch("tfm_toolkit.backends.attribution.os.link", side_effect=PermissionError(errno.EACCES, "denied")), \
                 patch("tfm_toolkit.backends.attribution.shutil.copyfile") as copy:
                with self.assertRaises(PermissionError):
                    _stage_tabpfn_paths(blob, [record])
                copy.assert_not_called()
            self.assertTrue(created)
            self.assertTrue(all(not path.exists() for path in created))
            with patch("tfm_toolkit.backends.attribution.TemporaryDirectory", side_effect=temporary), \
                 patch("tfm_toolkit.backends.attribution.os.link", side_effect=OSError(errno.EXDEV, "cross device")), \
                 patch("tfm_toolkit.backends.attribution.shutil.copyfile", side_effect=lambda src, dst: Path(dst).write_bytes(b"tampered")):
                with self.assertRaisesRegex(ValueError, "SHA256/size"):
                    _stage_tabpfn_paths(blob, [record])
            self.assertTrue(all(not path.exists() for path in created))

    def test_factory_list_staging_lives_through_lazy_prediction_and_cleans_failed_fit(self):
        with tempfile.TemporaryDirectory() as directory:
            blob = Path(directory) / "blob"
            blob.write_bytes(b"tiny fake verified checkpoint")
            snapshot = Path(directory) / "snapshot.safetensors"
            snapshot.symlink_to(blob)
            regular = Path(directory) / "regular.safetensors"
            regular.write_bytes(blob.read_bytes())
            records = [self.record(snapshot), self.record(regular)]
            features = pd.DataFrame({"x": [0., 1.]})
            staged = []
            class SDK:
                def __init__(self, **options):
                    self.paths = options["model_path"]
                    staged.extend(self.paths)
                def fit(self, X, y):
                    self.predict(X)  # Mirror pinned SDK resolve-before-suffix dispatch.
                def predict(self, X):
                    for path in self.paths:
                        assert Path(path).resolve().suffix == ".safetensors"
                        assert Path(path).read_bytes() == b"tiny fake verified checkpoint"
                    return X.x.to_numpy()
            module = SimpleNamespace(TabPFNRegressor=SDK)
            with patch.dict(sys.modules, {"tabpfn": module}), \
                 patch("tfm_toolkit.backends.attribution.metadata.version", return_value="10.3.0"), \
                 patch("tfm_toolkit.backends.attribution._verify_tabpfn", return_value={"checkpoint_files": records}):
                prepared = prepare_attribution_backend("tabpfn", "regression", features, features.x,
                    device="cpu", model_path=[str(snapshot), regular], checkpoint_revision="a" * 40)
                gc.collect()
                self.assertEqual(prepared.predict(features).tolist(), [0., 1.])
                self.assertEqual(staged[1], regular)
                self.assertEqual(prepared.provenance["checkpoint_path_staging"][0]["method"], "hardlink")
                self.assertEqual(prepared.provenance["checkpoint_path_staging"][1]["method"], "unchanged")
                stage_dir = Path(prepared._checkpoint_staging.name)
                del prepared
                gc.collect()
                self.assertFalse(stage_dir.exists())
                created = []
                def temporary(**kwargs):
                    owner = tempfile.TemporaryDirectory(**kwargs)
                    created.append(Path(owner.name))
                    return owner
                with patch("tfm_toolkit.backends.attribution.TemporaryDirectory", side_effect=temporary), \
                     patch.object(SDK, "fit", side_effect=RuntimeError("stub failed fit")):
                    with self.assertRaisesRegex(RuntimeError, "stub failed fit"):
                        prepare_attribution_backend("tabpfn", "regression", features, features.x,
                            device="cpu", model_path=[str(snapshot), regular], checkpoint_revision="a" * 40)
                self.assertTrue(all(not path.exists() for path in created))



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
