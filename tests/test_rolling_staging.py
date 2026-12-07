"""Offline contracts for authenticated snapshot metadata and bytes."""

from hashlib import sha1, sha256
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from tfm_toolkit.tools.evaluation.rolling_forecast_backtests.stage_data import plan, verify_file


class StagingTests(unittest.TestCase):
    def test_source_plan_keeps_official_case_and_deduplicates_tracks(self):
        paths = ["LOOP_SEATTLE/H/dataset_info.json", "LOOP_SEATTLE/H/state.json",
                 "saugeenday/D/dataset_info.json", "saugeenday/D/state.json", "README.md"]
        siblings = [SimpleNamespace(rfilename=path) for path in paths]
        sources, selected = plan(["loop_seattle/H/short", "loop_seattle/H/long"], siblings)
        self.assertEqual(sources, ["LOOP_SEATTLE/H"])
        self.assertEqual([f.rfilename for f in selected], paths[:2] + ["README.md"])
        with self.assertRaisesRegex(ValueError, "Unsafe"):
            plan(["loop_seattle/H/short"], siblings + [SimpleNamespace(rfilename="../escape")])

    def test_checksums_reject_same_size_tampering_for_git_and_lfs(self):
        payload = b"original"
        git_id = sha1(b"blob 8\0" + payload).hexdigest()
        lfs = SimpleNamespace(sha256=sha256(payload).hexdigest())
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "data.arrow"
            for metadata in (None, lfs):
                file = SimpleNamespace(rfilename="data.arrow", size=8, blob_id=git_id, lfs=metadata)
                path.write_bytes(payload)
                self.assertEqual(verify_file(root, file)["sha256"], sha256(payload).hexdigest())
                path.write_bytes(b"modified")
                with self.assertRaisesRegex(ValueError, "checksum"):
                    verify_file(root, file)


if __name__ == "__main__":
    unittest.main()
