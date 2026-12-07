"""Pure smoke configuration, checksum and receipt contracts; no model downloads."""
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from tfm_toolkit.tools.decision.classification_probability_calibration import kumo_studio_smoke as smoke


class KumoCalibrationSmokeContracts(unittest.TestCase):
    def test_manifest_duration_is_accepted_by_gnu_timeout(self):
        tool = shutil.which("timeout")
        if not tool:
            self.skipTest("GNU timeout is checked on the Linux submission host")
        version = subprocess.run([tool, "--version"], capture_output=True, text=True, check=True)
        if "GNU" not in version.stdout:
            self.skipTest("Requires GNU coreutils timeout")
        line = next(row for row in Path(smoke.__file__).with_suffix(".yaml").read_text().splitlines()
                    if row.startswith("command: ["))
        arguments = [value.strip() for value in line[len("command: ["):-1].split(",")]
        subprocess.run([tool, *arguments[1:4], sys.executable, "-c", "pass"],
                       capture_output=True, check=True, timeout=5)

    def test_classifier_only_pins_and_reference_mode(self):
        self.assertEqual(smoke.CHECKPOINT_SHA256, "1ff91f484e19021aaf7d9eff6cc07e6d95a60b4aaad473e83e2ab2c3bfd2b617")
        self.assertIn("/3c3e10bbdb590ace29e7026847f92db3c603096d/small/classifier.pt", smoke.CHECKPOINT_URL)
        self.assertNotIn("regressor", smoke.CHECKPOINT_URL)
        self.assertEqual(smoke.model_options(Path("/scratch/classifier.pt")),
                         {"task": "classification", "checkpoint_path": "/scratch/classifier.pt", "size": "small",
                          "device": "cuda", "seed": 42, "num_estimators": 8,
                          "estimator_batch_size": 1, "reuse_model": True})
        self.assertIn(smoke.PROVIDER_COMMIT, smoke.PROVIDER_URL)
        self.assertEqual(smoke.PROVIDER_SHA256, "0e0e41c27776f64086590cec2c9579d53b0684ad3b1da23ac388bd12dd070fa0")

    def test_commands_preserve_canonical_partition_seed_and_source_verification(self):
        capture, evaluate = smoke.commands(Path("/results/pilot"), "c"*40, "/runtime/python")
        for command in (capture, evaluate):
            for flag in ("--asset-root", "--official-splits", "--metadata", "--metadata-sha256", "--metadata-revision"):
                self.assertIn(flag, command)
            self.assertEqual(command[command.index("--seed")+1], "19")
            self.assertEqual(command[command.index("--source-commit")+1], "c"*40)
        self.assertEqual(capture[capture.index("--factory")+1], "calibration_external_kumo:Kumo")
        self.assertEqual(capture[capture.index("--dataset")+1], "churn")
        self.assertEqual(capture[capture.index("--max-splits")+1], "1")
        self.assertEqual(capture[capture.index("--cpus")+1], "3")
        self.assertIn("--capture-dir", evaluate)

    def test_private_overlay_cpu_bounds_and_request_marker(self):
        environment = smoke.environment(Path("/workspace"), Path("/private/scratch"), {"SLURM_JOB_ID": "42"})
        self.assertEqual(environment["PYTHONPATH"], "/private/scratch/sdk:/private/scratch/provider-source:/workspace/src")
        self.assertEqual(environment["SLURM_JOB_ID"], "42")
        self.assertEqual(environment["UV_CACHE_DIR"], "/private/scratch/uv-cache")
        for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            self.assertEqual(environment[key], "3")
        self.assertEqual(smoke.job_identity("a"*32, {})["job_id"], "request:"+"a"*32)
        self.assertEqual(smoke.job_identity("a"*32, {"SLURM_JOB_ID": "42"})["job_id"], "42")
        manifest = Path(smoke.__file__).with_suffix(".yaml").read_text()
        self.assertIn("--kill-after=15s, 885s", manifest)
        self.assertIn("environment: tabular-eval-runtime:v1", manifest)
        self.assertIn("read_only: true", manifest)
        setup = smoke.setup_command("/runtime/python", Path("/private/scratch"), Path("/private/sdk.whl"))
        self.assertIn("--no-deps", setup)
        self.assertIn("--offline", setup)
        self.assertEqual(setup[setup.index("--target")+1], "/private/scratch/sdk")

    def test_download_hash_and_size_checks_precede_finalizing_a_file(self):
        blob = b"small-fixture"
        digest = hashlib.sha256(blob).hexdigest()
        module = smoke.__name__ + ".urllib.request.urlopen"
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "provider.py"
            with patch(module, return_value=io.BytesIO(blob)), patch(smoke.__name__+".time.monotonic", return_value=1):
                receipt = smoke.download("https://fixture", target, digest, deadline=10)
            self.assertEqual(target.read_bytes(), blob)
            self.assertEqual(receipt["sha256"], digest)
            rejected = Path(directory) / "rejected.py"
            with patch(module, return_value=io.BytesIO(blob)), patch(smoke.__name__+".time.monotonic", return_value=1):
                with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                    smoke.download("https://fixture", rejected, "0"*64, deadline=10)
            self.assertFalse(rejected.exists())
            oversize = Path(directory) / "oversize.py"
            with patch(module, return_value=io.BytesIO(blob)), patch(smoke.__name__+".time.monotonic", return_value=1):
                with self.assertRaisesRegex(ValueError, "size bound"):
                    smoke.download("https://fixture", oversize, digest, deadline=10, max_bytes=1)
            self.assertFalse(oversize.exists())

    def test_source_verified_smoke_completion_requires_every_budget_and_exact_provider_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            (output / "capture").mkdir()
            (output / "evaluation").mkdir()
            config = {"factory_source_sha256": smoke.PROVIDER_SHA256}
            (output / "capture/capture-config.json").write_text(json.dumps(config))
            (output / "capture/record-index.json").write_text(json.dumps({"records": [
                {"backend": "kumo", "dataset": "churn", "split_id": "churn/r0f0"}]}))
            report = {"successful_splits_by_budget": {"128": 1, "512": 1, "full": 1},
                      "official_partitions_verified": True, "source_regimes_and_calibration_boundaries_verified": True,
                      "all_methods_completed": True}
            summary = {"criterion_status": "unverified", "backends": {"kumo": report}}
            summary_path = output / "evaluation/summary.json"
            summary_path.write_text(json.dumps(summary))
            (output / "evaluation/failures.json").write_text("[]")
            self.assertEqual(smoke.verify_results(output), summary)
            report["successful_splits_by_budget"]["512"] = 0
            summary_path.write_text(json.dumps(summary))
            with self.assertRaisesRegex(RuntimeError, "every calibration budget"):
                smoke.verify_results(output)
            config["factory_source_sha256"] = "0"*64
            (output / "capture/capture-config.json").write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, "provider source hash"):
                smoke.verify_results(output)


if __name__ == "__main__":
    unittest.main()
