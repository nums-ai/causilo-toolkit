"""Bounded capture replay must preserve metrics and reject unbound sources."""
import copy
from contextlib import redirect_stdout
import hashlib
import io
from itertools import count
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tfm_toolkit.tools.decision.classification_probability_calibration.benchmark import (
    CaptureRecords, main, run, run_capture,
)
from tfm_toolkit.tools.decision.classification_probability_calibration.capture import row_hash


def tiny_record(dataset):
    # A low-support class deliberately exercises the operational raw fallback,
    # avoiding pointless optimization in a transport/memory contract fixture.
    return {"backend": "causilo", "dataset": dataset, "split_id": f"{dataset}/r0f0",
            "regime": "iid", "classes": ["a", "b"], "official_train_ids": [0, 1, 10, 11],
            "model_fit_ids": [0, 1], "calibration_ids": [10, 11], "test_ids": [20, 21],
            "p_calibration": [[.8, .2], [.3, .7]], "y_calibration": ["a", "b"],
            "p_test": [[.7, .3], [.4, .6]], "y_test": ["a", "b"],
            "budgets": {"full": [0, 1]}, "budget_exclusions": {"128": "Pool too small", "512": "Pool too small"},
            "provenance": {"model_version": "fixture", "execution_mode": "saved",
                           "device": "cpu", "job_id": "fixture", "git_commit": "fixture", "seed": 19}}


def write_capture(directory, records):
    directory = Path(directory)
    (directory / "records").mkdir()
    entries = []
    for number, record in enumerate(records):
        path = f"records/{number}.json"
        (directory / path).write_text(json.dumps(record))
        entries.append({**{key: record[key] for key in ("backend", "dataset", "split_id")}, "path": path})
    index = {"schema_version": 1, "metadata": {"seed": 19, "capture_source": "fixture"}, "records": entries}
    (directory / "record-index.json").write_text(json.dumps(index))
    return index


class StreamingCalibrationContracts(unittest.TestCase):
    def test_frozen_index_hash_rejects_changed_prediction_content(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            index = write_capture(root, [tiny_record("first")])
            path = root / "records/0.json"
            index["records"][0]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            (root/"record-index.json").write_text(json.dumps(index))
            source = CaptureRecords(root)
            record = json.loads(path.read_text())
            record["p_test"][0] = [.1, .9]
            path.write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError, "frozen index SHA256"):
                list(source)

    def test_reader_is_lazy_for_record_contents(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            records = [tiny_record("first"), tiny_record("second")]
            write_capture(root, records)
            original = Path.read_bytes
            observed = []

            def track(path):
                observed.append(path.name)
                return original(path)

            with patch.object(Path, "read_bytes", track):
                source = CaptureRecords(root)
                self.assertEqual(observed, ["record-index.json"])
                iterator = iter(source)
                self.assertEqual(next(iterator)["dataset"], "first")
                self.assertEqual(observed, ["record-index.json", "0.json"])
                self.assertEqual(len(source.record_hashes), 1)
                # A mutation before the next step is observed then, proving no
                # eager parse/copy of the second record was hidden in creation.
                changed = copy.deepcopy(records[1])
                changed["p_test"] = [[.6, .4], [.2, .8]]
                (root / "records/1.json").write_text(json.dumps(changed))
                self.assertEqual(next(iterator)["p_test"], changed["p_test"])
                self.assertEqual(observed, ["record-index.json", "0.json", "1.json"])

    def test_streamed_metrics_reliability_and_verification_equal_small_bundle(self):
        records = [tiny_record("first"), tiny_record("second")]
        expected = {(r["dataset"], r["split_id"]) for r in records}
        hashes = {(r["dataset"], r["split_id"]): (row_hash(r["official_train_ids"]), row_hash(r["test_ids"]))
                  for r in records}
        verifier_calls = []

        def verify(record):
            verifier_calls.append(record["dataset"])
            return True

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_capture(root, records)
            options = {"expected": expected, "official_hashes": hashes, "source_verifier": verify, "bootstrap": 2}
            with patch("tfm_toolkit.tools.decision.classification_probability_calibration.benchmark.time.perf_counter",
                       side_effect=count()):
                regular = run({"schema_version": 1, "records": records}, **options)
                streamed = run_capture(root, root / "output", **options)
            for key in ("summary", "failures", "records_provenance"):
                self.assertEqual(streamed[key], regular[key])
            proper = ("backend", "dataset", "split_id", "method", "budget", "log_loss", "brier", "accuracy", "fallback_reason")
            self.assertEqual([{key: row[key] for key in proper} for row in streamed["scores"]],
                             [{key: row[key] for key in proper} for row in regular["scores"]])
            reliability = json.loads((root / "output/reliability.json").read_text())
            self.assertEqual(reliability, regular["reliability"])
            self.assertEqual(streamed["stream"]["reliability_rows"], len(reliability))
            self.assertNotIn("reliability", streamed)
            self.assertEqual(verifier_calls, ["first", "second", "first", "second"])
            self.assertTrue(streamed["summary"]["backends"]["causilo"]["official_partitions_verified"])
            self.assertTrue(list((root / "output/reliability-plots").glob("*.svg")))

    def test_record_content_mutation_changes_combined_reproduction_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            records = [tiny_record("first"), tiny_record("second")]
            write_capture(root, records)
            first = CaptureRecords(root)
            list(first)
            first_hashes = first.reproduction()
            records[1]["p_test"] = [[.6, .4], [.2, .8]]
            (root / "records/1.json").write_text(json.dumps(records[1]))
            second = CaptureRecords(root)
            list(second)
            second_hashes = second.reproduction()
            self.assertEqual(first_hashes["index_sha256"], second_hashes["index_sha256"])
            self.assertNotEqual(first_hashes["input_sha256"], second_hashes["input_sha256"])
            self.assertEqual(second_hashes["record_content_sha256"][1]["sha256"],
                             hashlib.sha256((root / "records/1.json").read_bytes()).hexdigest())

    def test_stream_keeps_source_verification_failures_and_their_gate(self):
        records = [tiny_record("first"), tiny_record("second")]

        def verify(record):
            return record["dataset"] != "second"

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_capture(root, records)
            regular = run({"schema_version": 1, "records": records}, source_verifier=verify, bootstrap=2)
            streamed = run_capture(root, root / "output", source_verifier=verify, bootstrap=2)
            self.assertEqual(streamed["failures"], regular["failures"])
            self.assertEqual(streamed["records_provenance"], regular["records_provenance"])
            self.assertTrue(streamed["failures"])
            self.assertEqual({row["dataset"] for row in streamed["scores"]}, {"first"})
            report = streamed["summary"]["backends"]["causilo"]
            self.assertFalse(report["source_regimes_and_calibration_boundaries_verified"])
            self.assertEqual(report["criterion_status"], "unverified")

    def test_capture_cli_writes_content_bound_reproduction_and_incremental_reliability(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_capture(root, [tiny_record("first"), tiny_record("second")])
            output = root / "output"
            arguments = ["benchmark", "--capture-dir", str(root), "--output", str(output), "--bootstrap", "2"]
            with patch("sys.argv", arguments), redirect_stdout(io.StringIO()):
                main()
            reproduction = json.loads((output / "reproduction.json").read_text())
            self.assertEqual(reproduction["index_sha256"], hashlib.sha256((root / "record-index.json").read_bytes()).hexdigest())
            self.assertEqual(len(reproduction["record_content_sha256"]), 2)
            self.assertEqual(reproduction["metadata"]["capture_source"], "fixture")
            self.assertTrue(json.loads((output / "reliability.json").read_text()))
            self.assertFalse((output / "reliability.json.partial").exists())

    def test_path_traversal_absolute_and_symlink_escape_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "capture"
            root.mkdir()
            index = write_capture(root, [tiny_record("first")])
            outside = Path(directory) / "outside.json"
            outside.write_text(json.dumps(tiny_record("first")))
            (root / "records/escape.json").symlink_to(outside)
            for path in ("../outside.json", str(outside), "records/escape.json"):
                index["records"][0]["path"] = path
                (root / "record-index.json").write_text(json.dumps(index))
                with self.subTest(path=path), self.assertRaisesRegex(ValueError, "inside capture-dir"):
                    CaptureRecords(root)

    def test_index_identity_mismatch_duplicate_identity_and_duplicate_paths_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            records = [tiny_record("first"), tiny_record("second")]
            index = write_capture(root, records)
            records[0]["dataset"] = "impostor"
            (root / "records/0.json").write_text(json.dumps(records[0]))
            with self.assertRaisesRegex(ValueError, "identity differs"):
                next(iter(CaptureRecords(root)))
            duplicate = copy.deepcopy(index)
            duplicate["records"][1].update({key: duplicate["records"][0][key]
                                            for key in ("backend", "dataset", "split_id")})
            (root / "record-index.json").write_text(json.dumps(duplicate))
            with self.assertRaisesRegex(ValueError, "Duplicate backend"):
                CaptureRecords(root)
            duplicate = copy.deepcopy(index)
            duplicate["records"][1]["path"] = duplicate["records"][0]["path"]
            (root / "record-index.json").write_text(json.dumps(duplicate))
            with self.assertRaisesRegex(ValueError, "Duplicate record paths"):
                CaptureRecords(root)

    def test_duplicate_json_keys_in_index_and_record_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            index = write_capture(root, [tiny_record("first")])
            (root / "record-index.json").write_text(json.dumps(index)[:-1] + ', "schema_version": 1}')
            with self.assertRaisesRegex(ValueError, "Duplicate JSON key"):
                CaptureRecords(root)
            (root / "record-index.json").write_text(json.dumps(index))
            file = root / "records/0.json"
            file.write_text(file.read_text()[:-1] + ', "dataset": "first"}')
            with self.assertRaisesRegex(ValueError, "Duplicate JSON key"):
                next(iter(CaptureRecords(root)))

    def test_incomplete_reader_cannot_publish_a_complete_hash_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_capture(root, [tiny_record("first"), tiny_record("second")])
            source = CaptureRecords(root)
            next(iter(source))
            with self.assertRaisesRegex(ValueError, "complete replay"):
                source.reproduction()
            with self.assertRaisesRegex(ValueError, "single-use"):
                next(iter(source))

    def test_late_identity_failure_leaves_only_an_explicit_partial_reliability_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            records = [tiny_record("first"), tiny_record("second")]
            write_capture(root, records)
            records[1]["split_id"] = "impostor/r0f0"
            (root / "records/1.json").write_text(json.dumps(records[1]))
            output = root / "output"
            with self.assertRaisesRegex(ValueError, "identity differs"):
                run_capture(root, output, bootstrap=2)
            self.assertFalse((output / "reliability.json").exists())
            self.assertTrue((output / "reliability.json.partial").exists())


if __name__ == "__main__":
    unittest.main()
