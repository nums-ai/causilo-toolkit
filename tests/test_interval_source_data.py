import hashlib
import json
from pathlib import Path
import pickle
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from tfm_toolkit.tools.decision.regression_prediction_intervals.source_data import (
    load_published_source,
)


class PublishedSourceTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.dataset = "tiny_fixture"
        name_hash = hashlib.sha256(json.dumps(self.dataset, separators=(",", ":")).encode()).hexdigest()
        self.folder = self.root / "published-sources" / "beyondarena" / name_hash
        self.folder.mkdir(parents=True)
        index = pd.Index([17, 3, 17, 9, 8, 4], name="original")
        self.X = pd.DataFrame({"feature": range(6), "group": ["b", "a", "a", "c", "d", "d"],
                               "time": [0.25, 1.5, 1.5, 4.0, 5.25, 7.0]}, index=index)
        self.y = pd.Series(np.arange(6, dtype=float), index=index, name="target")
        self.splits = [{"repeat": 0, "fold": 1, "train": [2, 0, 1, 3], "test": [5, 4]}]
        self.policy = {"regime": "group_time", "group_key": "group", "time_key": "time"}
        self.write_fixture()

    def write_fixture(self, *, structured_hashes=False, receipt_changes=None):
        for name, value in (("X.pkl", self.X), ("y.pkl", self.y)):
            with (self.folder / name).open("wb") as stream:
                pickle.dump(value, stream)
        (self.folder / "splits.json").write_text(json.dumps(self.splits))
        files = {name: hashlib.sha256((self.folder / name).read_bytes()).hexdigest()
                 for name in ("X.pkl", "y.pkl", "splits.json")}
        if structured_hashes:
            files = {name: {"sha256": value} for name, value in files.items()}
        receipt = {"dataset": self.dataset, "rows": len(self.X), "columns": self.X.shape[1],
                   "splits": len(self.splits), "files": files}
        receipt.update(receipt_changes or {})
        (self.folder / "receipt.json").write_text(json.dumps(receipt))

    def load(self, policy=None):
        return load_published_source(self.root, self.dataset, self.policy if policy is None else policy)

    def test_success_preserves_source_indexes_features_and_official_row_order(self):
        for structured in (False, True):
            with self.subTest(structured_hashes=structured):
                self.write_fixture(structured_hashes=structured)
                source = self.load()
                pd.testing.assert_frame_equal(source.X, self.X)
                pd.testing.assert_series_equal(source.y, self.y)
                pd.testing.assert_series_equal(source.groups, self.X.group)
                pd.testing.assert_series_equal(source.timestamps, self.X.time)
                self.assertEqual(source.splits["r0f1"]["train"], [2, 0, 1, 3])
                self.assertEqual(source.splits["r0f1"]["test"], [5, 4])
                self.assertEqual(source.receipt_sha256,
                                 hashlib.sha256((self.folder / "receipt.json").read_bytes()).hexdigest())
                groups, times = source.validate_train_policy([2, 0, 1, 3])
                pd.testing.assert_series_equal(groups, self.X.group.iloc[[2, 0, 1, 3]])
                pd.testing.assert_series_equal(times, self.X.time.iloc[[2, 0, 1, 3]])

    def test_member_hashes_and_receipt_identity_are_checked_before_unpickling(self):
        for name in ("X.pkl", "y.pkl", "splits.json"):
            with self.subTest(tampered=name):
                self.write_fixture()
                with (self.folder / name).open("ab") as stream:
                    stream.write(b"tampered")
                with patch("pickle.load", side_effect=AssertionError("must not unpickle")):
                    with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                        self.load()
        self.write_fixture(receipt_changes={"dataset": "another_dataset"})
        with patch("pickle.load", side_effect=AssertionError("must not unpickle")):
            with self.assertRaisesRegex(ValueError, "identity mismatch"):
                self.load()
        self.write_fixture()
        receipt = json.loads((self.folder / "receipt.json").read_text())
        del receipt["files"]["splits.json"]
        (self.folder / "receipt.json").write_text(json.dumps(receipt))
        with self.assertRaisesRegex(ValueError, "valid SHA256 for splits.json"):
            self.load()

    def test_target_alignment_shape_and_receipt_dimensions(self):
        self.y = self.y.iloc[::-1]
        self.write_fixture()
        with self.assertRaisesRegex(ValueError, "aligned"):
            self.load()
        self.y = pd.Series(range(6), index=self.X.index).to_frame("target")
        self.write_fixture()
        self.assertIsInstance(self.load().y, pd.Series)
        self.y["second_target"] = 1
        self.write_fixture()
        with self.assertRaisesRegex(ValueError, "target Series"):
            self.load()
        self.y = self.y.target
        self.write_fixture(receipt_changes={"rows": 7})
        with self.assertRaisesRegex(ValueError, "receipt rows"):
            self.load()

    def test_policy_is_explicit_and_missing_columns_do_not_fall_back_to_iid(self):
        policies = [({}, "explicit"), ({"regime": "unknown"}, "explicit"),
                    ({"regime": "group_time", "group_key": "group"}, "time_key"),
                    ({"regime": "group_time", "time_key": "time"}, "group_key"),
                    ({"regime": "temporal", "time_key": "absent"}, "absent"),
                    ({"regime": "group", "group_key": "absent"}, "absent"),
                    ({"regime": "iid", "group_key": "group"}, "contradicts")]
        for policy, message in policies:
            with self.subTest(policy=policy), self.assertRaisesRegex(ValueError, message):
                self.load(policy)
        iid = self.load({"regime": "iid"})
        self.assertIsNone(iid.groups)
        self.assertIsNone(iid.timestamps)
        self.assertEqual(iid.validate_train_policy([0, 1]), (None, None))

    def test_invalid_official_splits_are_rejected_without_row_coercion(self):
        cases = [([{"repeat": 0, "fold": 0, "train": [0, 1], "test": [1, 2]}], "overlapping"),
                 ([{"repeat": 0, "fold": 0, "train": [0, 0], "test": [2]}], "duplicate row"),
                 ([{"repeat": 0, "fold": 0, "train": [0], "test": [6]}], "out-of-range"),
                 ([{"repeat": 0, "fold": 0, "train": [0.0], "test": [2]}], "integer row"),
                 ([{"repeat": 0, "fold": 0, "train": [True], "test": [2]}], "integer row"),
                 ([{"repeat": -1, "fold": 0, "train": [0], "test": [2]}], "nonnegative"),
                 ([self.splits[0], self.splits[0]], "Duplicate published split")]
        for splits, message in cases:
            self.splits = splits
            self.write_fixture()
            with self.subTest(splits=splits), self.assertRaisesRegex(ValueError, message):
                self.load()
        self.splits = {"splits": cases[0][0]}
        self.write_fixture()
        with self.assertRaisesRegex(ValueError, "split list"):
            self.load()

    def test_missing_policy_values_are_validated_only_inside_selected_train(self):
        self.X.loc[self.X.index == 8, "group"] = None
        self.X.loc[self.X.index == 4, "time"] = np.nan
        self.write_fixture()
        source = self.load()
        source.validate_train_policy([2, 0, 1, 3])
        self.assertTrue(pd.isna(source.groups.iloc[4]))
        self.assertTrue(pd.isna(source.timestamps.iloc[5]))
        with self.assertRaisesRegex(ValueError, "null group"):
            source.validate_train_policy([0, 4])
        with self.assertRaisesRegex(ValueError, "null timestamp"):
            source.validate_train_policy([0, 5])

    def test_selected_policy_types_are_checked_and_numeric_clocks_keep_fractional_values(self):
        self.X["time"] = ["2020-01-02T00:00:00Z", "2020-01-01T00:00:00+00:00"] * 3
        self.write_fixture()
        source = self.load()
        _, times = source.validate_train_policy([0, 1])
        self.assertTrue(pd.api.types.is_datetime64_any_dtype(times.dtype))
        self.assertEqual(str(times.dt.tz), "UTC")
        self.assertGreater(times.iloc[0], times.iloc[1])
        self.assertIsInstance(source.timestamps.iloc[0], str)
        for column, values, message in [
            ("group", [1, "a", "a", "c", "d", "d"], "incomparable group"),
            ("group", [[1], [2], [3], [4], [5], [6]], "unhashable"),
            ("time", [0.25, "2020-01-01", 1, 2, 3, 4], "incomparable timestamp"),
            ("time", ["not-a-time"] * 6, "unparseable"),
            ("time", [float("inf"), 1, 2, 3, 4, 5], "nonfinite timestamp"),
        ]:
            with self.subTest(column=column, values=values):
                X = self.X.copy()
                X[column] = values
                self.X = X
                self.write_fixture()
                policy = {"regime": "group", "group_key": "group"} if column == "group" else {
                    "regime": "temporal", "time_key": "time"}
                with self.assertRaisesRegex(ValueError, message):
                    self.load(policy).validate_train_policy([0, 1])


if __name__ == "__main__":
    unittest.main()
