"""Offline Kumo staging contracts with mocked Hub and installed provider code."""

from hashlib import sha1, sha256
import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch


SOURCE = Path(__file__).resolve().parents[1] / "src/tfm_toolkit/tools/evaluation/rolling_forecast_backtests/studio/kumo_runtime.py"
SPEC = importlib.util.spec_from_file_location("rolling_kumo_runtime", SOURCE)
runtime = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runtime)


class KumoRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.payload = b"weights"
        self.config = b"{}"
        self.events = []
        self.weight_metadata = SimpleNamespace(rfilename=runtime.CHECKPOINT_FILE,
            size=len(self.payload), lfs=SimpleNamespace(sha256=sha256(self.payload).hexdigest(), size=len(self.payload)))
        self.config_metadata = SimpleNamespace(rfilename="config.json",
            blob_id=sha1(b"blob 2\0" + self.config).hexdigest())
        self.info = SimpleNamespace(sha=runtime.MODEL_REVISION,
                                    siblings=[self.config_metadata, self.weight_metadata])
        self.return_revision = runtime.MODEL_REVISION
        self.installed_revision = runtime.CODE_REVISION
        self.native_class = Mock()

        def installed(name):
            self.assertEqual(name, "structured-data-models")
            direct = dict(vcs_info=dict(vcs="git", commit_id=self.installed_revision))
            return SimpleNamespace(version="fixture-only", read_text=lambda filename: json.dumps(direct))

        def model_info(repository, **kwargs):
            self.events.append(("metadata", repository, kwargs))
            return self.info

        def api(**kwargs):
            self.assertEqual(kwargs, dict(token=False))
            return SimpleNamespace(model_info=model_info)

        def download(**kwargs):
            self.events.append(("download", kwargs))
            path = Path(kwargs["cache_dir"]) / "models--nvidia--Kumo-Tabular" / "snapshots" / self.return_revision / kwargs["filename"]
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(self.config if kwargs["filename"] == "config.json" else self.payload)
            return str(path)

        self.download = Mock(side_effect=download)
        self.module_import = Mock(return_value=SimpleNamespace(KumoTabular=self.native_class))
        hub = SimpleNamespace(HfApi=api, hf_hub_download=self.download)
        patches = [patch.object(runtime, "distribution", side_effect=installed),
            patch.object(runtime, "import_module", self.module_import),
            patch.multiple(runtime, CHECKPOINT_SHA256=sha256(self.payload).hexdigest(), CHECKPOINT_BYTES=len(self.payload)),
            patch.dict("sys.modules", huggingface_hub=hub),
            patch.dict(os.environ, {"HF_HUB_OFFLINE":"0"})]
        for item in patches:
            item.start()
            self.addCleanup(item.stop)

    def test_anonymous_tag_metadata_precedes_download_and_actual_bytes_are_verified(self):
        proof = runtime.prepare_kumo(self.root)
        self.assertEqual(self.events[0][0], "metadata")
        metadata = self.events[0]
        self.assertEqual(metadata[1], runtime.MODEL_REPOSITORY)
        self.assertEqual(metadata[2], dict(revision=runtime.MODEL_TAG, files_metadata=True, token=False))
        self.assertEqual([item[1]["filename"] for item in self.events[1:]], ["config.json", runtime.CHECKPOINT_FILE])
        for _, request in self.events[1:]:
            self.assertEqual(request["revision"], runtime.MODEL_TAG)
            self.assertIs(request["token"], False)
            self.assertIs(request["local_files_only"], False)
            self.assertEqual(request["cache_dir"], str(self.root.resolve() / "hub"))
        self.assertEqual(proof["sha256"], sha256(self.payload).hexdigest())
        self.assertEqual(proof["bytes"], len(self.payload))
        self.assertEqual(proof["code_revision"], runtime.CODE_REVISION)
        self.assertEqual(proof["model_revision"], runtime.MODEL_REVISION)
        self.assertEqual(proof["cache_root"], str(self.root.resolve()))
        self.assertEqual(Path(proof["checkpoint"]).parents[1].name, runtime.MODEL_REVISION)
        self.module_import.assert_called_once_with("sdm.models")
        self.native_class.assert_not_called()
        self.assertEqual(os.environ["HF_HUB_OFFLINE"], "0")

    def test_wrong_installed_code_or_changed_tag_cannot_download(self):
        self.installed_revision = "bad"
        with self.assertRaisesRegex(RuntimeError, "pinned Git revision"):
            runtime.prepare_kumo(self.root)
        self.assertEqual(self.events, [])
        self.module_import.assert_not_called()
        self.installed_revision = runtime.CODE_REVISION
        self.info.sha = "bad"
        with self.assertRaisesRegex(RuntimeError, "release tag"):
            runtime.prepare_kumo(self.root)
        self.download.assert_not_called()

    def test_published_weight_digest_or_size_changes_cannot_download(self):
        self.weight_metadata.lfs.sha256 = "bad"
        with self.assertRaisesRegex(RuntimeError, "Published Kumo LFS SHA256"):
            runtime.prepare_kumo(self.root)
        self.weight_metadata.lfs.sha256 = sha256(self.payload).hexdigest()
        self.weight_metadata.size = 1
        with self.assertRaisesRegex(RuntimeError, "Published Kumo checkpoint size"):
            runtime.prepare_kumo(self.root)
        self.download.assert_not_called()

    def test_actual_byte_tampering_and_wrong_snapshot_path_are_rejected(self):
        self.payload = b"damaged"
        with self.assertRaisesRegex(RuntimeError, "checkpoint checksum or size"):
            runtime.prepare_kumo(self.root)
        self.payload = b"weights"
        self.return_revision = "bad"
        with self.assertRaisesRegex(RuntimeError, "snapshot revision"):
            runtime.prepare_kumo(self.root)

    def test_actual_config_git_blob_is_checked_and_optional_lfs_metadata_is_not_invented(self):
        self.config = b"xx"
        with self.assertRaisesRegex(RuntimeError, "config differs"):
            runtime.prepare_kumo(self.root)
        self.config = b"{}"
        self.weight_metadata.lfs = None
        self.weight_metadata.size = None
        proof = runtime.prepare_kumo(self.root)
        self.assertEqual(proof["sha256"], sha256(self.payload).hexdigest())
        self.assertIsNone(proof["published_weight_metadata"]["lfs_sha256"])

    def test_offline_mode_fails_before_any_staging_side_effect(self):
        with patch.dict(os.environ, {"HF_HUB_OFFLINE":"1"}):
            with self.assertRaisesRegex(RuntimeError, "HF_HUB_OFFLINE=0"):
                runtime.prepare_kumo(self.root)
        self.module_import.assert_not_called()
        self.assertEqual(self.events, [])

    def test_wrapper_constructs_one_provider_and_consumes_each_context_immediately(self):
        calls = []
        def prepare(xc, yc, levels):
            calls.append(("prepare", xc, yc, levels))
            def predict(xq):
                calls.append(("predict", xc, yc, xq))
                return (xc, yc, xq)
            return predict
        factory = Mock(return_value=SimpleNamespace(prepare_quantiles=prepare))
        wrapper = runtime.SynchronousKumoBackend(SimpleNamespace(KumoTabularBackend=factory), device="cpu", seed=42)
        self.assertEqual(wrapper.forecast_quantiles("history1", "labels1", "query1", (.1,.5,.9)),
                         ("history1", "labels1", "query1"))
        self.assertEqual(wrapper.forecast_quantiles("history2", "labels2", "query2", (.1,.5,.9)),
                         ("history2", "labels2", "query2"))
        factory.assert_called_once_with(device="cpu", seed=42)
        self.assertEqual([item[0] for item in calls], ["prepare", "predict", "prepare", "predict"])
        self.assertEqual(calls[3], ("predict", "history2", "labels2", "query2"))

    def test_wrapper_rejects_an_invalid_prepare_capability(self):
        providers = SimpleNamespace(KumoTabularBackend=lambda **kwargs: SimpleNamespace(prepare_quantiles=lambda *args:None))
        wrapper = runtime.SynchronousKumoBackend(providers, device="cpu", seed=42)
        with self.assertRaisesRegex(RuntimeError, "did not return a callable"):
            wrapper.forecast_quantiles("x", "y", "q", (.5,))


if __name__ == "__main__":
    unittest.main()
