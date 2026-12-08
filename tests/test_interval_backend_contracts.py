"""Offline SDK contracts; fake SDKs never download weights or load Torch."""

from contextlib import nullcontext
import hashlib
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from tfm_toolkit.tools.decision.regression_prediction_intervals.backends import kumo, tabpfn


class Tensor:
    def __init__(self, values):
        self.values = np.asarray(values)

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.values


class Generator:
    def __init__(self, *, device):
        self.device = device

    def manual_seed(self, seed):
        self.seed = seed
        return self


class Table:
    calls = []

    @classmethod
    def from_pandas(cls, frame, *, stypes, device):
        cls.calls.append((frame.copy(), dict(stypes), device))
        return SimpleNamespace(frame=frame.copy())


class KumoModel:
    def __init__(self, **options):
        self.options = options
        self.queries = []
        self.invalid = None

    def fit(self, *, x, y, **options):
        self.fit_x, self.fit_y, self.fit_options = x, y, options

    def predict(self, table):
        self.queries.append(table.frame.copy())
        point = table.frame.x.to_numpy(float)
        values = [point-2, point, point+3]
        if self.invalid == "cross":
            values = [point+3, point, point-2]
        elif self.invalid == "nan":
            values[1] = np.full(len(point), np.nan)
        return {q:SimpleNamespace(numerical=Tensor(v[:, None]))
                for q,v in zip(("q050", "q500", "q950"), values)}


class TabPFNModel:
    @classmethod
    def create_default_for_version(cls, model_version, **options):
        result = cls()
        result.model_version, result.options = model_version, options
        result.queries = []
        result.invalid = None
        return result

    def fit(self, features, labels):
        self.fit_x, self.fit_y = features.copy(), labels.copy()

    def predict(self, rows, *, output_type, quantiles=None):
        self.queries.append((rows.copy(), output_type, quantiles))
        point = rows.x.to_numpy(float)
        if output_type == "mean":
            return np.full(len(point), np.nan) if self.invalid == "point_nan" else point+100
        values = [point-2, point, point+3]
        if self.invalid == "cross":
            values = [point+3, point, point-2]
        elif self.invalid == "nan":
            values[1] = np.full(len(point), np.nan)
        return values


class BackendContractTests(unittest.TestCase):
    def setUp(self):
        self.X = pd.DataFrame({"x":[1.,2.,3.], "category":pd.Categorical(["a","b","a"])})
        self.y = pd.Series([1.,2.,3.], index=self.X.index)
        self.query = pd.DataFrame({"category":pd.Categorical(["a","b","a"]),
                                   "x":[9.,4.,9.]}, index=[7,3,7])
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.kumo_checkpoint = root/"snapshots"/kumo.CHECKPOINT_REVISION/"small"/"regressor.pt"
        self.kumo_checkpoint.parent.mkdir(parents=True)
        self.kumo_checkpoint.write_bytes(b"kumo-fixture")
        self.tabpfn_checkpoint = root/tabpfn.CHECKPOINT_FILENAME
        self.tabpfn_checkpoint.write_bytes(b"tabpfn-fixture")
        self.hf_download = Mock(return_value=str(self.kumo_checkpoint))
        modules = {"torch":SimpleNamespace(inference_mode=nullcontext, Generator=Generator),
                   "huggingface_hub":SimpleNamespace(hf_hub_download=self.hf_download),
                   "sdm":SimpleNamespace(TableTensor=Table),
                   "sdm.models":SimpleNamespace(KumoTabular=KumoModel),
                   "tabpfn":SimpleNamespace(TabPFNRegressor=TabPFNModel),
                   "tabpfn.constants":SimpleNamespace(ModelVersion=SimpleNamespace(V3_5="v3.5"))}
        self.enterContext(patch.dict(sys.modules, modules))
        self.enterContext(patch.dict(os.environ, {"HF_HUB_OFFLINE":"1"}))
        self.enterContext(patch.object(kumo, "version", return_value="0.3.0"))
        self.enterContext(patch.object(tabpfn, "version", return_value="10.3.0"))
        self.enterContext(patch.object(kumo, "SMALL_CHECKPOINT_SHA256", hashlib.sha256(b"kumo-fixture").hexdigest()))
        self.enterContext(patch.object(tabpfn, "CHECKPOINT_SHA256", hashlib.sha256(b"tabpfn-fixture").hexdigest()))
        Table.calls = []

    def make(self, backend):
        if backend == "kumo":
            return kumo.KumoCapture(self.X, self.y, seed=27, n_estimators=2)
        return tabpfn.TabPFNCapture(self.X, self.y, checkpoint=self.tabpfn_checkpoint,
                                   seed=27, n_estimators=2)

    def test_kumo_complete_schema_pinned_cache_and_frozen_fit(self):
        capture = self.make("kumo")
        self.hf_download.assert_called_once_with(repo_id="nvidia/Kumo-Tabular",
            filename="small/regressor.pt", revision="v1.0.1", local_files_only=True)
        self.assertEqual(capture.config["schema"], {"x":"numerical", "category":"categorical"})
        self.assertEqual(capture.model.options, dict(task="regression",size="small",pretrained=True,device="cuda"))
        self.assertEqual(capture.model.fit_options["num_estimators"], 2)
        self.assertEqual(capture.model.fit_options["generator"].seed, 27)
        pd.testing.assert_frame_equal(capture.model.fit_x.frame, self.X)
        native = capture.native(self.query)
        self.assertEqual(native.index.tolist(), [7,3,7])
        np.testing.assert_array_equal(native.to_numpy(), [[7.,9.,12.],[2.,4.,7.],[7.,9.,12.]])
        self.assertEqual(capture.predict(self.query).tolist(), [9.,4.,9.])
        self.assertEqual(capture.model.queries[-1].columns.tolist(), ["x","category"])

    def test_tabpfn_list_quantiles_mean_and_explicit_checkpoint(self):
        capture = self.make("tabpfn")
        self.assertEqual(capture.model.model_version, "v3.5")
        self.assertEqual(capture.model.options["model_path"], str(self.tabpfn_checkpoint))
        self.assertEqual(capture.model.options["n_estimators"], 2)
        self.assertEqual(capture.model.options["random_state"], 27)
        self.assertEqual(capture.model.options["fit_mode"], "fit_with_cache")
        self.assertEqual(capture.model.options["n_preprocessing_jobs"], 1)
        self.assertNotIn("ignore_pretraining_limits", capture.model.options)
        pd.testing.assert_frame_equal(capture.model.fit_x, self.X)
        result = capture.native(self.query)
        self.assertEqual(result.index.tolist(), [7,3,7])
        np.testing.assert_array_equal(result.to_numpy(), [[7.,9.,12.],[2.,4.,7.],[7.,9.,12.]])
        self.assertEqual(capture.predict(self.query).tolist(), [109.,104.,109.])
        self.assertEqual(capture.model.queries[0][2], [.05,.5,.95])
        self.assertEqual(capture.model.queries[-1][0].columns.tolist(), ["x","category"])

    def test_tabpfn_extensionless_blob_link_rejects_and_named_hardlink_works(self):
        blob=self.tabpfn_checkpoint.with_name("verified-hf-blob-without-extension")
        self.tabpfn_checkpoint.rename(blob)
        self.tabpfn_checkpoint.symlink_to(blob)
        with self.assertRaisesRegex(ValueError,"real named safetensors"):
            self.make("tabpfn")
        self.tabpfn_checkpoint.unlink()
        os.link(blob,self.tabpfn_checkpoint)
        capture=self.make("tabpfn")
        self.assertEqual(capture.model.options["model_path"],str(self.tabpfn_checkpoint))
        self.assertEqual(self.tabpfn_checkpoint.resolve().suffix,".safetensors")

    def test_tabpfn_records_checkpoint_resolved_limits_instead_of_generic_defaults(self):
        original=TabPFNModel.fit
        def fit(model,X,y):
            original(model,X,y)
            model.inference_config_=SimpleNamespace(MAX_NUMBER_OF_SAMPLES=1000000,
                MAX_NUMBER_OF_FEATURES=20000,SUBSAMPLE_SAMPLES=None)
            model.n_estimators_=2
        with patch.object(TabPFNModel,"fit",fit):
            capture=self.make("tabpfn")
        self.assertEqual(capture.config["resolved_inference_limits"]["MAX_NUMBER_OF_SAMPLES"],1000000)
        self.assertEqual(capture.config["resolved_inference_limits"]["MAX_NUMBER_OF_FEATURES"],20000)
        self.assertIsNone(capture.config["resolved_inference_limits"]["SUBSAMPLE_SAMPLES"])
        self.assertEqual(capture.config["resolved_n_estimators"],2)

    def test_native_outputs_reject_crossing_and_nonfinite(self):
        for backend in ("kumo", "tabpfn"):
            for invalid in ("cross", "nan"):
                with self.subTest(backend=backend, invalid=invalid):
                    capture = self.make(backend)
                    capture.model.invalid = invalid
                    with self.assertRaisesRegex(ValueError, "invalid native"):
                        capture.native(self.query)
        capture = self.make("tabpfn")
        capture.model.invalid = "point_nan"
        with self.assertRaisesRegex(ValueError, "invalid point"):
            capture.predict(self.query)

    def test_empty_queries_and_feature_schema_failures(self):
        for backend in ("kumo", "tabpfn"):
            capture = self.make(backend)
            self.assertEqual(capture.native(self.query.iloc[:0]).shape, (0,3))
            self.assertEqual(len(capture.predict(self.query.iloc[:0])), 0)
            self.assertEqual(capture.model.queries, [])
            with self.assertRaisesRegex(ValueError, "exactly"):
                capture.native(self.query.drop(columns="category"))
            with self.assertRaisesRegex(ValueError, "index-aligned"):
                if backend == "kumo":
                    kumo.KumoCapture(self.X, self.y.iloc[::-1])
                else:
                    tabpfn.TabPFNCapture(self.X, self.y.iloc[::-1], checkpoint=self.tabpfn_checkpoint)

    def test_kumo_rejects_feature_omission_and_ambiguous_schema(self):
        with self.assertRaisesRegex(ValueError, "500"):
            kumo.KumoCapture(pd.DataFrame(np.zeros((3,501)),columns=[str(i) for i in range(501)]), self.y)
        with self.assertRaisesRegex(ValueError, "every feature"):
            kumo.KumoCapture(self.X, self.y, stypes={"x":"numerical"})
        objects = self.X.assign(category=["a","b","a"])
        with self.assertRaisesRegex(ValueError, "explicit supported schema"):
            kumo.KumoCapture(objects, self.y)
        explicit = kumo.KumoCapture(objects, self.y, stypes={"x":"numerical","category":"categorical"})
        self.assertEqual(explicit.config["schema"]["category"], "categorical")

    def test_kumo_wide_native_profile_requires_explicit_opt_in_and_preserves_inputs(self):
        wide=self.X.copy()
        extra=pd.DataFrame(np.zeros((len(wide),499)),index=wide.index,columns=[f"extra{i}" for i in range(499)])
        wide=pd.concat([wide,extra],axis=1)
        capture=kumo.KumoCapture(wide,self.y,allow_feature_subsampling=True)
        pd.testing.assert_frame_equal(capture.model.fit_x.frame,wide)
        self.assertEqual(capture.config["input_feature_count"],501)
        self.assertEqual(capture.config["estimator_feature_cap"],500)
        self.assertTrue(capture.config["allow_feature_subsampling"])

    def test_wrong_sdk_or_checkpoint_fails_before_fit(self):
        with patch.object(kumo, "version", return_value="0.2.0"):
            with self.assertRaisesRegex(ValueError, "0.3.0"):
                self.make("kumo")
        with patch.object(tabpfn, "version", return_value="9.0.0"):
            with self.assertRaisesRegex(ValueError, "10.3.0"):
                self.make("tabpfn")
        with patch.object(kumo, "SMALL_CHECKPOINT_SHA256", "wrong"):
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                self.make("kumo")
        with patch.object(tabpfn, "CHECKPOINT_SHA256", "wrong"):
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                self.make("tabpfn")
        with patch.dict(os.environ, {"HF_HUB_OFFLINE":"0"}):
            with self.assertRaisesRegex(ValueError, "HF_HUB_OFFLINE"):
                self.make("kumo")


if __name__ == "__main__":
    unittest.main()
