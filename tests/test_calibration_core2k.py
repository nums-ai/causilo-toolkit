"""Official-source identity and full-run preparation contracts."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import os
from unittest.mock import patch

import pandas as pd

from tfm_toolkit.tools.decision.classification_probability_calibration.capture import row_hash, validate_plan
from tfm_toolkit.tools.decision.classification_probability_calibration.core2k import (
    file_hash, load_published, prepare_plan, freeze_config, record_entry,
    write_bundle, write_record_index,
)
from tfm_toolkit.tools.decision.classification_probability_calibration.source import resolve_source_commit


class Core2KCaptureContracts(unittest.TestCase):
    def test_archive_revision_is_explicit_and_must_match_a_real_checkout(self):
        revision = "c" * 40
        module = "tfm_toolkit.tools.decision.classification_probability_calibration.source.subprocess.check_output"
        with patch.dict(os.environ, {}, clear=True), patch(module, side_effect=OSError("no .git")):
            self.assertEqual(resolve_source_commit(revision), revision)
            self.assertIsNone(resolve_source_commit(required=False))
            with self.assertRaisesRegex(ValueError, "pass --source-commit"):
                resolve_source_commit()
        with patch.dict(os.environ, {}, clear=True), patch(module, return_value="d"*40+"\n"):
            with self.assertRaisesRegex(ValueError, "differs from the current"):
                resolve_source_commit(revision)

    def test_index_and_optional_bundle_preserve_record_bytes_without_eager_loading(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "records").mkdir()
            records = [{"backend": "fixture", "dataset": "d", "split_id": f"d/r0f{i}",
                        "p_test": [[.2,.8]], "classes": ["no", "yes"]} for i in range(2)]
            entries = []
            for i, record in enumerate(records):
                path = root / "records" / f"{i}.json"
                path.write_text(json.dumps(record))
                entries.append(record_entry(root, path, record))
            config = {"seed": 19}
            write_record_index(root, config, entries)
            self.assertEqual(json.loads((root/"record-index.json").read_text())["records"], entries)
            with patch.object(Path, "read_bytes", side_effect=AssertionError("no full record reads")), \
                    patch.object(Path, "read_text", side_effect=AssertionError("no full record reads")):
                write_bundle(root, config, entries)
            bundle = json.loads((root/"probabilities.json").read_text())
            self.assertEqual(bundle["records"], records)
            self.assertEqual(bundle["metadata"], config)
            (root/entries[0]["path"]).write_text("{}")
            with self.assertRaisesRegex(ValueError, "changed after"):
                write_bundle(root, config, entries)
            self.assertEqual(json.loads((root/"probabilities.json").read_text()), bundle)

    def test_record_index_rejects_a_mismatched_task_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "record.json"
            record = {"backend": "fixture", "dataset": "d", "split_id": "d/r0f0"}
            path.write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError, "identity"):
                record_entry(root, path, {**record, "split_id": "d/r0f1"})

    def test_resume_config_is_atomic_and_never_rewritten_when_identical(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "capture-config.json"
            config = {"git_commit": "same", "tool_source_sha256": {"capture.py": "abc"}}
            freeze_config(path, config)
            with patch.object(Path, "write_text", side_effect=AssertionError("must not rewrite")):
                freeze_config(path, config)
            changed = {**config, "tool_source_sha256": {"capture.py": "changed-dirty-source"}}
            with self.assertRaisesRegex(ValueError, "different frozen"):
                freeze_config(path, changed)

    def test_source_receipt_and_file_hashes_are_verified(self):
        with tempfile.TemporaryDirectory() as root:
            name = "fixture-abcdef012345"
            key = hashlib.sha256(json.dumps(name, separators=(",", ":")).encode()).hexdigest()
            directory = Path(root) / "published-sources" / "beyondarena" / key
            directory.mkdir(parents=True)
            pd.DataFrame({"x": [1, 2, 3]}).to_pickle(directory / "X.pkl")
            pd.Series([0, 1, 0]).to_pickle(directory / "y.pkl")
            (directory / "splits.json").write_text(json.dumps([
                {"repeat": 0, "fold": 0, "train": [0, 1], "test": [2]}]))
            receipt = {"dataset": name, "files": {n: file_hash(directory/n)
                       for n in ("X.pkl", "y.pkl", "splits.json")}}
            (directory / "receipt.json").write_text(json.dumps(receipt))
            frame, labels, splits, _ = load_published(root, "fixture", {"tabarena_task_name": name})
            self.assertEqual(len(frame), 3)
            self.assertEqual(labels.tolist(), [0, 1, 0])
            self.assertEqual(splits[(0, 0)], ([0, 1], [2]))
            (directory / "splits.json").write_text("[]")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                load_published(root, "fixture", {"tabarena_task_name": name})

    def test_pinned_partition_hash_must_match_before_planning(self):
        frame = pd.DataFrame({"x": range(40)})
        y = pd.Series([0, 1]*20)
        train, test = list(range(32)), list(range(32, 40))
        metadata = {"task_type": "random", "group_on": "", "time_on": ""}
        prepared, plan, target = prepare_plan("fixture", "fixture/r0f0", metadata,
            frame, y, {(0, 0): (train, test)}, 19, (row_hash(train), row_hash(test)))
        validate_plan(plan, prepared)
        self.assertEqual(set(plan["model_fit_ids"]) | set(plan["calibration_ids"]), set(train))
        self.assertEqual(prepared[target].tolist(), y.tolist())
        with self.assertRaisesRegex(ValueError, "pinned official split"):
            prepare_plan("fixture", "fixture/r0f0", metadata, frame, y,
                {(0, 0): (train[::-1], test)}, 19, (row_hash(train), row_hash(test)))

    def test_regime_metadata_columns_are_excluded_from_model_features(self):
        frame = pd.DataFrame({"x": range(256), "entity": [i//8 for i in range(256)]})
        y = pd.Series([0, 1]*128)
        train, test = list(range(192)), list(range(192, 256))
        meta = {"task_type": "grouped", "group_on": "entity", "time_on": ""}
        prepared, plan, _ = prepare_plan("fixture", "fixture/r0f0", meta, frame, y,
            {(0, 0): (train, test)}, 19, (row_hash(train), row_hash(test)))
        validate_plan(plan, prepared)
        self.assertIn("entity", plan["exclude_columns"])
        self.assertIn(plan["group_column"], plan["exclude_columns"])

    def test_source_replay_rejects_relabeling_a_grouped_task_as_iid(self):
        import numpy as np
        from tfm_toolkit.tools.decision.classification_probability_calibration.capture import capture
        from tfm_toolkit.tools.decision.classification_probability_calibration.source import saved_source_verifier
        with tempfile.TemporaryDirectory() as root:
            name = "fixture-abcdef012345"
            key = hashlib.sha256(json.dumps(name, separators=(",", ":")).encode()).hexdigest()
            directory = Path(root) / "published-sources" / "beyondarena" / key
            directory.mkdir(parents=True)
            frame = pd.DataFrame({"x": range(256), "entity": [i//8 for i in range(256)]})
            y = pd.Series([0, 1]*128)
            train, test = list(range(192)), list(range(192, 256))
            frame.to_pickle(directory/"X.pkl")
            y.to_pickle(directory/"y.pkl")
            (directory/"splits.json").write_text(json.dumps([
                {"repeat": 0, "fold": 0, "train": train, "test": test}]))
            receipt = {"dataset": name, "files": {n: file_hash(directory/n)
                       for n in ("X.pkl", "y.pkl", "splits.json")}}
            (directory/"receipt.json").write_text(json.dumps(receipt))
            meta = {"fixture": {"task_type": "grouped", "group_on": "entity", "time_on": "",
                                "tabarena_task_name": name}}
            hashes = {("fixture", "fixture/r0f0"): (row_hash(train), row_hash(test))}
            prepared, plan, target = prepare_plan("fixture", "fixture/r0f0", meta["fixture"],
                frame, y, {(0, 0): (train, test)}, 19, hashes[("fixture", "fixture/r0f0")])
            plan["backend"] = "fixture"
            class Model:
                classes_ = [0, 1]
                def fit(self, X, y):
                    return self
                def predict_proba(self, X):
                    return np.tile([.5, .5], (len(X), 1))
            record = capture(prepared, target, plan, Model, {}, {"dataset_receipt": receipt})
            verify = saved_source_verifier(root, meta, hashes)
            self.assertTrue(verify(record))
            record["regime"] = "iid"
            with self.assertRaisesRegex(ValueError, "regime differs"):
                verify(record)


if __name__ == "__main__":
    unittest.main()
