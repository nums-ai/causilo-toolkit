"""Tiny immutable-index merge contracts, including failed split preservation."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tfm_toolkit.tools.decision.classification_probability_calibration.benchmark import CaptureRecords
from tfm_toolkit.tools.decision.classification_probability_calibration.pool_merge import merge_indexes, scan_record
from tfm_toolkit.tools.decision.classification_probability_calibration.source import file_hash


class PoolMergeContracts(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.directories, self.bindings = [], {}
        self.expected = {("d", "d/r0f0")}
        for backend in ("causilo", "kumo", "tabpfn"):
            directory = self.root/backend/"d"/"attempt-0001"
            directory.mkdir(parents=True)
            config = {"backend": backend, "git_commit": "a"*40, "seed": 19,
                      "pool_fraction": .25, "cpus": 4, "factory": f"{backend}:Model",
                      "model_options": {"mode": "frozen"}}
            record = {"backend": backend, "dataset": "d", "split_id": "d/r0f0",
                      "p_test": [[.3, .7]], "nested": {"escaped": 'é\\\"{}[]'}}
            if backend == "tabpfn":
                record.update(status="failed", reason="Explicit fixture capability failure")
            path = directory/"record.json"
            path.write_text(json.dumps(record))
            index = {"schema_version": 1, "metadata": config, "records": [
                {key: record[key] for key in ("backend", "dataset", "split_id")} |
                {"path": "record.json", "sha256": file_hash(path)}]}
            (directory/"capture-config.json").write_text(json.dumps(config))
            (directory/"record-index.json").write_text(json.dumps(index))
            self.directories.append(directory)
            self.bindings[str(directory)] = file_hash(directory/"record-index.json")

    def merge(self, **kwargs):
        return merge_indexes(self.root, self.directories, self.expected,
                             expected_index_hashes=self.bindings, **kwargs)

    def test_all_backends_stream_compatible_and_failure_remains_attempted(self):
        originals = {d: (d/"record.json").read_bytes() for d in self.directories}
        report = self.merge()
        self.assertTrue(report["full_attempted_coverage"])
        self.assertEqual(report["attempted_records"], 3)
        self.assertEqual(report["status_counts"], {"ok": 2, "failed": 1})
        source = CaptureRecords(self.root)
        records = list(source)
        self.assertEqual(len(records), 3)
        self.assertEqual(next(r for r in records if r["backend"] == "tabpfn")["status"], "failed")
        self.assertEqual(len(source.reproduction()["record_content_sha256"]), 3)
        for directory, original in originals.items():
            self.assertEqual((directory/"record.json").read_bytes(), original)

    def test_original_index_and_record_hash_are_both_required(self):
        directory = self.directories[0]
        with self.assertRaisesRegex(ValueError, "Original index hash"):
            merge_indexes(self.root, self.directories, self.expected, expected_index_hashes={})
        path = directory/"record.json"
        path.write_text(path.read_text()+" ")
        with self.assertRaisesRegex(ValueError, "record hash"):
            self.merge()

    def test_identity_cannot_be_replaced_even_when_record_hash_is_updated(self):
        directory = self.directories[0]
        record = json.loads((directory/"record.json").read_text())
        record["dataset"] = "other"
        (directory/"record.json").write_text(json.dumps(record))
        index = json.loads((directory/"record-index.json").read_text())
        index["records"][0]["sha256"] = file_hash(directory/"record.json")
        (directory/"record-index.json").write_text(json.dumps(index))
        self.bindings[str(directory)] = file_hash(directory/"record-index.json")
        with self.assertRaisesRegex(ValueError, "identity"):
            self.merge()

    def test_duplicate_attempts_rejected_and_missing_coverage_is_explicit(self):
        self.directories.append(self.directories[0])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.merge()
        self.directories = self.directories[:2]
        with self.assertRaisesRegex(ValueError, "missing"):
            self.merge()
        self.assertFalse((self.root/"record-index.json").exists())
        report = self.merge(require_full=False)
        self.assertFalse(report["full_attempted_coverage"])
        self.assertEqual(report["missing"][0]["backend"], "tabpfn")

    def test_mixed_frozen_backend_config_and_path_escape_rejected(self):
        first = self.directories[0]
        extra = self.root/"extra"
        extra.mkdir()
        config = json.loads((first/"capture-config.json").read_text())
        config["model_options"]["mode"] = "changed"
        (extra/"capture-config.json").write_text(json.dumps(config))
        (extra/"record-index.json").write_text(json.dumps({"schema_version": 1,
            "metadata": config, "records": []}))
        self.bindings[str(extra)] = file_hash(extra/"record-index.json")
        self.directories.append(extra)
        with self.assertRaisesRegex(ValueError, "Mixed frozen"):
            self.merge()
        self.directories.pop()
        index = json.loads((first/"record-index.json").read_text())
        index["records"][0]["path"] = "../record.json"
        (first/"record-index.json").write_text(json.dumps(index))
        self.bindings[str(first)] = file_hash(first/"record-index.json")
        with self.assertRaisesRegex(ValueError, "path"):
            self.merge()

    def test_large_arrays_are_skipped_and_unicode_chunk_boundary_is_safe(self):
        path = self.root/"wide.json"
        # Just over one reader chunk; this is a tiny parsing fixture, not data analysis.
        path.write_text('{"p_test":['+','.join(['0.5']*20000)+'],"backend":"kumo",'
                        '"dataset":"dé","split_id":"dé/r0f0"}')
        loads = json.loads
        def no_arrays(value, *args, **kwargs):
            if isinstance(value, str) and value.lstrip().startswith("["):
                self.fail("Probability arrays must not be JSON-materialized by merger")
            return loads(value, *args, **kwargs)
        with patch("json.loads", side_effect=no_arrays):
            identity, checksum = scan_record(path)
        self.assertEqual(identity["dataset"], "dé")
        self.assertEqual(checksum, file_hash(path))


if __name__ == "__main__":
    unittest.main()
