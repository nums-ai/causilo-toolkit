import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tfm_toolkit.tools.interpretation.per_prediction_feature_attribution.execution import execution_identity, python_source_identity, verify_source


class ExecutionTest(unittest.TestCase):
    def test_source_fingerprint_detects_code_tampering(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "model.py"
            source.write_text("VALUE = 1\n")
            original = python_source_identity(root)
            (root / "notes.txt").write_text("not Python runtime source")
            self.assertEqual(original, python_source_identity(root))
            source.write_text("VALUE = 2\n")
            changed = python_source_identity(root)
            self.assertNotEqual(original, changed)
            with patch("tfm_toolkit.tools.interpretation.per_prediction_feature_attribution.execution.python_source_identity", return_value=changed):
                with self.assertRaisesRegex(ValueError, "differs"):
                    verify_source("a" * 40, original["python_source_sha256"])

    def test_pool_identity_does_not_require_undocumented_slurm_variable(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"RESULT_DIR": directory}, clear=True):
            identity = execution_identity("pool", "a" * 32)
            self.assertEqual(identity["request_id"], "a" * 32)
            self.assertIsNone(identity["job_id"])
            self.assertEqual(identity["identity_verification"], "scheduler_receipt_required")
            with self.assertRaises(ValueError):
                execution_identity("pool")

    def test_studio_requires_allocation_and_full_git_revision(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(RuntimeError):
                execution_identity()
        with patch.dict(os.environ, {"SLURM_JOB_ID": "1234"}, clear=True):
            self.assertEqual(execution_identity()["job_id"], "1234")
        with self.assertRaisesRegex(ValueError, "40-character"):
            verify_source("1234567")

    def test_managed_studio_can_use_receipt_when_container_omits_slurm(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"NUMS_RESULT_DIR": directory}, clear=True):
            identity = execution_identity("studio", "b" * 32)
            self.assertIsNone(identity["job_id"])
            self.assertEqual(identity["request_id"], "b" * 32)
            self.assertEqual(identity["identity_verification"], "scheduler_receipt_required")


if __name__ == "__main__":
    unittest.main()
