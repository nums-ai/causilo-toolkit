"""Official-source identity and full-run preparation contracts."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import pandas as pd

from tfm_toolkit.tools.decision.classification_probability_calibration.capture import row_hash, validate_plan
from tfm_toolkit.tools.decision.classification_probability_calibration.core2k import (
    file_hash, load_published, prepare_plan,
)


class Core2KCaptureContracts(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
