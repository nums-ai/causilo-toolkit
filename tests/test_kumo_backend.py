"""CPU contracts for the optional local adapter; no checkpoint inference."""

from contextlib import contextmanager
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from tfm_toolkit import Predictor
from tfm_toolkit.backends.kumo import Kumo


@contextmanager
def fake_runtime():
    state = SimpleNamespace(inferred=[], tensors=[], models=[], loaded=[], override=None)

    class Table:
        @classmethod
        def from_pandas(cls, frame, stypes, *, device):
            tensor = SimpleNamespace(frame=frame.copy(), stypes=dict(stypes), device=device)
            state.tensors.append(tensor)
            return tensor

    class Generator:
        def __init__(self, *, device):
            self.device = device

        def manual_seed(self, seed):
            self.seed = seed
            return self

    class Model:
        def __init__(self, *, task, size, pretrained, device):
            self.task, self.size, self.device = task, size, device
            self.pretrained = pretrained
            self.models = {task: self}
            state.models.append(self)

        def load_state_dict(self, weights, *, strict):
            self.weights, self.strict = weights, strict

        def eval(self):
            self.evaluated = True

        def fit(self, *, x, y, **options):
            self.x, self.y, self.options = x, y, options

        def predict(self, x):
            if state.override is not None:
                frame = state.override(len(x.frame))
            elif self.task == "classification":
                probability = float(self.y.frame.target.mean())
                frame = pd.DataFrame({"1": [probability] * len(x.frame),
                                      "0": [1 - probability] * len(x.frame)})
            else:
                frame = pd.DataFrame({f"q{i:03d}": [float((i - 1) ** 2)] * len(x.frame)
                                      for i in range(999, 0, -1)})
            return SimpleNamespace(to_pandas=lambda: frame)

    def infer(frame):
        state.inferred.append(frame.copy())
        return {c: "numerical" for c in frame}

    def load(path, **options):
        state.loaded.append((path, options))
        return {"fixture": 1}

    modules = {"sdm": SimpleNamespace(infer_stypes=infer, TableTensor=Table,
                                     Stype=SimpleNamespace(categorical="categorical", numerical="numerical")),
               "sdm.models": SimpleNamespace(KumoTabular=Model),
               "torch": SimpleNamespace(Generator=Generator, load=load)}
    with patch.dict(sys.modules, modules), patch("tfm_toolkit.backends.kumo.version", return_value="0.3.0"):
        yield state


class KumoTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.checkpoint = Path(self.directory.name) / "approved-checkpoint.pt"
        self.checkpoint.write_bytes(b"not-model-weights; fake-runtime-only")
        self.X = pd.DataFrame({"x": [0., 1., 2.]}, index=[3, 4, 5])
        self.y = pd.Series(["z", "a", "z"], index=self.X.index)
        self.queries = pd.DataFrame({"x": [999., -1.]}, index=[7, 7])

    def backend(self, task="classification", **options):
        return Kumo(task, checkpoint_path=self.checkpoint, device="cpu", **options)

    def test_train_only_schema_class_codes_and_query_identity(self):
        with fake_runtime() as state:
            probability = self.backend().prepare_proba(self.X, self.y)(self.queries)
            self.assertEqual(len(state.inferred), 1)
            pd.testing.assert_frame_equal(state.inferred[0], self.X)
            self.assertEqual(state.models[0].y.frame.target.tolist(), [1, 0, 1])
            self.assertEqual(probability.columns.tolist(), ["a", "z"])
            self.assertEqual(probability.index.tolist(), [7, 7])
            np.testing.assert_allclose(probability.to_numpy(), [[1/3, 2/3]] * 2)
            self.assertFalse(state.models[0].pretrained)
            self.assertTrue(state.models[0].strict)
            self.assertEqual(state.loaded[0][1], {"map_location": "cpu", "weights_only": True})
            self.assertEqual(state.models[0].options["num_estimators"], 8)
            self.assertEqual(state.models[0].options["estimator_batch_size"], 1)
            self.assertEqual(state.models[0].options["generator"].seed, 42)

    def test_cuda_generator_matches_tensor_device(self):
        with fake_runtime() as state:
            backend = Kumo("classification", checkpoint_path=self.checkpoint, device="cuda:0")
            backend.prepare_proba(self.X, self.y)
            self.assertEqual(state.models[0].options["generator"].device, "cuda:0")
            self.assertTrue(all(t.device == "cuda:0" for t in state.tensors))

    def test_public_point_predictor_and_independent_contexts(self):
        with fake_runtime() as state:
            backend = self.backend()
            first = backend.prepare_proba(self.X, self.y)
            backend.prepare_proba(self.X, pd.Series(["a", "z", "a"], index=self.X.index))
            np.testing.assert_allclose(first(self.queries)["z"], [2/3, 2/3])
            self.assertEqual(len(state.models), 2)
            point = Predictor(backend=self.backend()).fit(self.X, self.y).predict(self.queries)
            self.assertEqual(point.tolist(), ["z", "z"])
            self.assertEqual(point.index.tolist(), [7, 7])

    def test_opt_in_resident_refit_rejects_stale_callbacks(self):
        with fake_runtime() as state:
            backend = self.backend(reuse_model=True)
            first = backend.prepare_proba(self.X, self.y)
            second = backend.prepare_proba(self.X, pd.Series(["a", "z", "a"], index=self.X.index))
            with self.assertRaisesRegex(RuntimeError, "replaced"):
                first(self.queries)
            np.testing.assert_allclose(second(self.queries)["z"], [1/3, 1/3])
            self.assertEqual(len(state.models), 1)
            self.assertEqual(len(state.loaded), 1)

    def test_regression_has_explicit_quantile_reduction(self):
        with fake_runtime():
            y = pd.Series([1., 2., 3.], index=self.X.index)
            mean = self.backend("regression").prepare(self.X, y)(self.queries)
            median = self.backend("regression", regression_summary="median").prepare(self.X, y)(self.queries)
            np.testing.assert_allclose(mean, np.mean(np.arange(999, dtype=float) ** 2))
            np.testing.assert_allclose(median, 499. ** 2)
            self.assertEqual(mean.index.tolist(), [7, 7])
            with self.assertRaisesRegex(ValueError, "classification"):
                self.backend("regression").prepare_proba(self.X, y)

    def test_invalid_probabilities_and_unexpected_columns_fail(self):
        with fake_runtime() as state:
            prepared = self.backend().prepare_proba(self.X, self.y)
            for values in ([.8, .8], [-.1, 1.1], [np.nan, .5]):
                state.override = lambda n, values=values: pd.DataFrame([values] * n, columns=["0", "1"])
                with self.assertRaisesRegex(ValueError, "probabilities"):
                    prepared(self.queries)
            state.override = lambda n: pd.DataFrame([[.4, .6]] * n, columns=["a", "b"])
            with self.assertRaisesRegex(ValueError, "encoded training classes"):
                prepared(self.queries)

    def test_query_schema_empty_rows_and_version_pin(self):
        with fake_runtime() as state:
            prepared = self.backend().prepare_proba(self.X, self.y)
            empty = prepared(self.queries.iloc[:0])
            self.assertEqual(empty.shape, (0, 2))
            with self.assertRaisesRegex(ValueError, "feature columns"):
                prepared(self.queries.rename(columns={"x": "other"}))
            with patch("tfm_toolkit.backends.kumo.version", return_value="0.4.0"):
                with self.assertRaisesRegex(RuntimeError, "0.3.0"):
                    self.backend().prepare_proba(self.X, self.y)
            self.assertEqual(len(state.models), 1)

    def test_local_checkpoint_and_aligned_labels_are_required(self):
        with self.assertRaisesRegex(ValueError, "local Kumo checkpoint"):
            Kumo("classification", checkpoint_path=Path(self.directory.name) / "absent.pt").prepare(self.X, self.y)
        with self.assertRaisesRegex(ValueError, "aligned"):
            self.backend().prepare(self.X, self.y.reset_index(drop=True))
        with fake_runtime():
            with self.assertRaisesRegex(ValueError, "two context classes"):
                self.backend().prepare(self.X, pd.Series(["a"] * 3, index=self.X.index))


if __name__ == "__main__":
    unittest.main()
