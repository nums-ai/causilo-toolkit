import hashlib
from pathlib import Path
import tempfile
import unittest

from tfm_toolkit.tools.decision.classification_probability_calibration.source import find_verified_checkpoint


class CheckpointSourceTest(unittest.TestCase):
    def test_content_pin_handles_non_hub_asset_layout_and_rejects_changed_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root/"classifier.safetensors"
            checkpoint.write_bytes(b"approved fixture")
            checksum = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            self.assertEqual(find_verified_checkpoint(root, checksum), checkpoint.resolve())
            checkpoint.write_bytes(b"changed fixture")
            with self.assertRaisesRegex(ValueError, "hash was not found"):
                find_verified_checkpoint(root, checksum)

    def test_candidate_scan_is_bounded(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("a", "b"):
                (root/(name+".safetensors")).write_bytes(b"fixture")
            with self.assertRaisesRegex(ValueError, "too many"):
                find_verified_checkpoint(root, "0"*64, max_candidates=1)

    def test_internal_cache_symlink_keeps_checkpoint_filename(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            blob = root/"hash-without-extension"
            blob.write_bytes(b"approved fixture")
            checkpoint = root/"classifier.safetensors"
            checkpoint.symlink_to(blob.name)
            result = find_verified_checkpoint(root, hashlib.sha256(blob.read_bytes()).hexdigest())
            self.assertEqual(result, checkpoint)
            self.assertEqual(result.suffix, ".safetensors")

    def test_symlink_cannot_escape_approved_asset(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)/"approved"
            root.mkdir()
            outside = Path(directory)/"outside.safetensors"
            outside.write_bytes(b"fixture")
            (root/"classifier.safetensors").symlink_to(outside)
            with self.assertRaisesRegex(ValueError, "escapes"):
                find_verified_checkpoint(root, hashlib.sha256(b"fixture").hexdigest())


if __name__ == "__main__":
    unittest.main()
