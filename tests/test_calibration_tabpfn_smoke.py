"""Tiny TabPFN pilot configuration/command/time contracts; no model downloads."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from tfm_toolkit.tools.decision.classification_probability_calibration import tabpfn_studio_smoke as smoke


class TabPFNCalibrationPilotContracts(unittest.TestCase):
    def test_original_checkpoint_mode_and_single_sdk_overlay_are_pinned(self):
        checkpoint = Path("/scratch/tabpfn-v3.5-20260909.safetensors")
        options = smoke.model_options(checkpoint)
        self.assertEqual(options["checkpoint_path"], str(checkpoint))
        self.assertEqual(options["checkpoint_sha256"], "ece4d67eadfea42eb0e610df5189bea60cb7f31073d81e9c7a019b76eacf0be3")
        self.assertEqual((options["n_estimators"], options["random_state"], options["fit_mode"], options["reuse_model"]),
                         (8, 42, "fit_with_cache", True))
        for command in smoke.setup_commands("/registered/python", Path("/scratch")):
            self.assertIn("--no-deps", command)
            self.assertIn("--require-hashes", command)
            self.assertEqual(command[command.index("--target")+1], "/scratch/sdk")
            self.assertNotIn("causilo", " ".join(command))
            self.assertNotIn("structured-data-models", " ".join(command))
        compile(smoke.PROBE, "<one-gpu-probe>", "exec")
        self.assertIn("torch.cuda.device_count() == 1", smoke.PROBE)
        self.assertNotIn("import sdm", smoke.PROBE)

    def test_generic_commands_keep_source_checks_and_calibration_seed(self):
        capture, evaluate = smoke.commands(Path("/results/pilot"), "c"*40, "/registered/python")
        for command in (capture, evaluate):
            for option in ("--asset-root", "--official-splits", "--metadata", "--metadata-sha256", "--metadata-revision"):
                self.assertIn(option, command)
            self.assertEqual(command[command.index("--source-commit")+1], "c"*40)
            self.assertEqual(command[command.index("--seed")+1], "19")
        self.assertEqual(capture[capture.index("--factory")+1], "calibration_external_tabpfn:TabPFN")
        self.assertEqual(capture[capture.index("--dataset")+1], "churn")
        self.assertEqual(capture[capture.index("--max-splits")+1], "1")
        self.assertEqual(capture[capture.index("--cpus")+1], "3")
        self.assertIn("--capture-dir", evaluate)

    def test_shared_deadline_keeps_cleanup_inside_the_gnu_valid_envelope(self):
        self.assertEqual(smoke.phase_seconds(100, now=20), 68)
        with self.assertRaisesRegex(TimeoutError, "cleanup window"):
            smoke.phase_seconds(100, now=88)
        manifest = Path(smoke.__file__).with_suffix(".yaml").read_text()
        command = next(line for line in manifest.splitlines() if line.startswith("command:"))
        values = [value.strip() for value in command.split("[", 1)[1].rstrip("]").split(",")]
        self.assertEqual(values[:4], ["timeout", "--signal=TERM", "--kill-after=15s", "885s"])
        self.assertEqual(885+15, smoke.HARD_SECONDS)
        binary = shutil.which("timeout")
        if binary:
            result = subprocess.run([binary, *values[1:4], sys.executable, "-c", "pass"],
                                    capture_output=True, text=True, timeout=2)
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_completed_pilot_requires_all_seven_methods_and_realized_budgets(self):
        methods = ("raw", "sigmoid", "isotonic", "temperature", "beta", "conventional_policy", "blend")
        rows = [{"backend": "tabpfn", "dataset": "churn", "split_id": "churn/r0f0",
                 "budget": budget, "method": method, "n_calibration_labels": int(budget) if budget != "full" else 600}
                for budget in ("128", "512", "full") for method in methods]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            (output/"evaluation").mkdir()
            path = output/"evaluation/scores.json"
            path.write_text(json.dumps(rows))
            with patch(smoke.__name__+".verify_smoke", return_value={"criterion_status": "unverified"}) as verifier:
                self.assertEqual(smoke.verify_results(output)["criterion_status"], "unverified")
                verifier.assert_called_once_with(output, "tabpfn", smoke.TABPFN_PROVIDER_SHA256)
                rows[0]["n_calibration_labels"] = 127
                path.write_text(json.dumps(rows))
                with self.assertRaisesRegex(ValueError, "label counts"):
                    smoke.verify_results(output)


if __name__ == "__main__":
    unittest.main()
