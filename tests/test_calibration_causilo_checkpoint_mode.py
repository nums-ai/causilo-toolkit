from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, call

from tfm_toolkit.tools.decision.classification_probability_calibration import studio_smoke as smoke


class CausiloCheckpointModeTest(unittest.TestCase):
    def test_mounted_mode_preserves_existing_approved_content_lookup(self):
        with patch.object(smoke, "find_verified_checkpoint", return_value=Path("/approved/model.safetensors")) as find:
            self.assertEqual(smoke.reference_checkpoint(), Path("/approved/model.safetensors"))
        find.assert_called_once_with("/inputs/causilo-weights/data", smoke.CHECKPOINT_SHA256)

    def test_download_requires_deadline_and_uses_exact_approved_snapshot(self):
        with self.assertRaisesRegex(ValueError, "bounded deadline"):
            smoke.reference_checkpoint(True)
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(smoke.tempfile, "mkdtemp", return_value=directory), \
                patch("tfm_toolkit.tools.decision.classification_probability_calibration.kumo_studio_smoke.download") as download:
            target = smoke.reference_checkpoint(True, deadline=123)
            self.assertEqual(target.name, "model.safetensors")
            self.assertEqual(download.call_args_list, [
                call(smoke.CHECKPOINT_URL, target, smoke.CHECKPOINT_SHA256,
                     deadline=123, max_bytes=1_200_000_000),
                call(smoke.CHECKPOINT_CONFIG_URL, target.with_name("config.json"),
                     smoke.CHECKPOINT_CONFIG_SHA256, deadline=123, max_bytes=64_000),
            ])
            self.assertIn("/4ca2275bae85014a19422e8c18fcf8f24c5c14e1/classifier/", smoke.CHECKPOINT_URL)


if __name__ == "__main__":
    unittest.main()
