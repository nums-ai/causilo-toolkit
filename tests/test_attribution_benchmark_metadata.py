"""Metadata-only CLI contracts; no benchmark requests or model execution."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from tfm_toolkit.tools.interpretation.per_prediction_feature_attribution import benchmark


class SyntheticMetadataTests(unittest.TestCase):
    versions = {"numpy": "2.5.5", "pandas": "2.3.3", "shap": "0.54.1",
                "shapiq": "1.9.0", "tfm-toolkit": "0.1.0"}
    source = {"commit": "a" * 40, "python_source_sha256": "b" * 64,
              "source_verification": "python_fingerprint_matches; commit_requires_scheduler_receipt"}
    receipt = {"execution_target": "studio", "job_id": None, "request_id": "c" * 32,
               "identity_verification": "scheduler_receipt_required"}

    def setUp(self):
        platform = patch.object(benchmark.platform, "platform", return_value="stub platform")
        platform.start()
        self.addCleanup(platform.stop)

    def test_managed_bundle_needs_no_git_and_validates_metadata_before_work(self):
        events = []
        def fixtures():
            events.append("fixtures")
            return None, None, {}  # No benchmark calculations.
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "audit.json"
            argv = ["benchmark", "--output", str(output), "--commit", "a" * 40,
                    "--source-sha256", "b" * 64, "--execution-id", "c" * 32]
            with patch.object(sys, "argv", argv), \
                 patch.object(benchmark, "verify_source", side_effect=lambda *args: (events.append("source"), self.source)[1]) as source, \
                 patch.object(benchmark, "execution_identity", side_effect=lambda *args: (events.append("receipt"), self.receipt)[1]) as receipt, \
                 patch.object(benchmark.subprocess, "check_output", side_effect=AssertionError("No .git in staged bundle")), \
                 patch.object(benchmark, "version", side_effect=lambda p: self.versions[p]), \
                 patch.object(benchmark, "fixtures", side_effect=fixtures), patch("sys.stdout"):
                benchmark.main()
            saved = json.loads(output.read_text())
        self.assertEqual(events, ["source", "receipt", "fixtures"])
        source.assert_called_once_with("a" * 40, "b" * 64)
        receipt.assert_called_once_with("studio", "c" * 32)
        self.assertEqual(saved["source"], self.source)
        self.assertIsNone(saved["git_dirty"])
        self.assertEqual(saved["request_id"], "c" * 32)
        self.assertEqual(saved["versions"], self.versions)
        self.assertEqual(saved["scope"], "synthetic development audit only")

    def test_pool_target_forwarding_and_source_or_receipt_failures_precede_work(self):
        with tempfile.TemporaryDirectory() as directory:
            for fail in ("source", "receipt", None):
                with self.subTest(fail=fail), patch.object(sys, "argv", ["benchmark", "--output",
                        str(Path(directory) / "audit.json"), "--commit", "a" * 40,
                        "--execution-target", "pool", "--execution-id", "c" * 32]), \
                     patch.object(benchmark, "verify_source", return_value=self.source,
                                  side_effect=ValueError("bad source") if fail == "source" else None), \
                     patch.object(benchmark, "execution_identity", return_value=self.receipt,
                                  side_effect=RuntimeError("bad receipt") if fail == "receipt" else None) as receipt, \
                     patch.object(benchmark, "version", side_effect=lambda p: self.versions[p]), \
                     patch.object(benchmark, "fixtures", return_value=(None, None, {})) as work, patch("sys.stdout"):
                    if fail:
                        with self.assertRaises((ValueError, RuntimeError)):
                            benchmark.main()
                        work.assert_not_called()
                    else:
                        benchmark.main()
                        receipt.assert_called_once_with("pool", "c" * 32)

    def test_local_checkout_metadata_is_collected_before_fixture_work(self):
        events = []
        def git(command, **kwargs):
            events.append("git")
            return "a" * 40 + "\n" if "rev-parse" in command else " M local.py\n"
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "audit.json"
            with patch.object(sys, "argv", ["benchmark", "--output", str(output)]), \
                 patch.object(benchmark.subprocess, "check_output", side_effect=git), \
                 patch.object(benchmark, "verify_source") as source, \
                 patch.object(benchmark, "execution_identity") as receipt, \
                 patch.object(benchmark, "version", side_effect=lambda p: self.versions[p]), \
                 patch.object(benchmark, "fixtures", side_effect=lambda: (events.append("fixtures"), (None, None, {}))[1]), \
                 patch("sys.stdout"):
                benchmark.main()
            saved = json.loads(output.read_text())
        self.assertEqual(events, ["git", "git", "fixtures"])
        self.assertTrue(saved["git_dirty"])
        source.assert_not_called()
        receipt.assert_not_called()

    def test_managed_options_without_declared_commit_fail_before_work(self):
        for option in (("--source-sha256", "b" * 64), ("--execution-target", "pool"),
                       ("--execution-id", "c" * 32)):
            with self.subTest(option=option), patch.object(sys, "argv", ["benchmark", "--output", "unused.json", *option]), \
                 patch.object(benchmark, "fixtures") as work, patch("sys.stderr"), \
                 self.assertRaises(SystemExit) as error:
                benchmark.main()
            self.assertEqual(error.exception.code, 2)
            work.assert_not_called()

    def test_local_metadata_or_package_failure_precedes_fixture_work(self):
        with tempfile.TemporaryDirectory() as directory:
            for fail in ("git", "version"):
                with self.subTest(fail=fail), patch.object(sys, "argv", ["benchmark", "--output",
                        str(Path(directory) / "audit.json")]), \
                     patch.object(benchmark.subprocess, "check_output", return_value="a" * 40,
                         side_effect=subprocess.CalledProcessError(128, "git") if fail == "git" else None), \
                     patch.object(benchmark, "version", side_effect=RuntimeError("missing package")), \
                     patch.object(benchmark, "fixtures") as work:
                    with self.assertRaises((subprocess.CalledProcessError, RuntimeError)):
                        benchmark.main()
                    work.assert_not_called()


if __name__ == "__main__":
    unittest.main()
