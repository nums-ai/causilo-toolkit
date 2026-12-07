"""Offline scalar-output contracts; no optional model runtimes are imported."""

import sys
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from tfm_toolkit.backends.attribution import prepare_attribution_backend


class Estimator:
    instances = []

    def __init__(self, **options):
        self.options = options
        self.classes_ = np.array(["no", "yes"])
        self.instances.append(self)

    def fit(self, features, labels):
        self.features, self.labels = features.copy(), labels.copy()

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


if __name__ == "__main__":
    unittest.main()
