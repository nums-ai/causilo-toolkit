"""Tiny original-format fixtures; these are not benchmark datasets."""
import hashlib
import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from tfm_toolkit.tools.evaluation.label_error_detection.datasets import (
    ADULT_COLUMNS, BEAN_COLUMNS, CAR_COLUMNS, COMPAS_COLUMNS, CREDIT_COLUMNS,
    MUSHROOM_COLUMNS, grouped_oof_folds, load_aqua_dataset,
)


@unittest.skipUnless(all(importlib.util.find_spec(p) for p in ("sklearn", "openpyxl")),
                     "optional dataset benchmark dependencies")
class DatasetContracts(unittest.TestCase):
    def test_all_random_splits_preserve_source_rows_and_truth(self):
        from sklearn.model_selection import train_test_split
        specs = [
            ("credit_fraud", "creditcard.csv", CREDIT_COLUMNS, "Class", [0, 1], False),
            ("mushrooms", "agaricus-lepiota.data", MUSHROOM_COLUMNS, "target", ["e", "p"], True),
            ("dry_bean", "Dry_Bean_Dataset.xlsx", BEAN_COLUMNS, "Class", ["SEKER", "CALI"], False),
            ("compas", "propublica_data_for_fairml.csv", COMPAS_COLUMNS, "Two_yr_Recidivism", [0, 1], False),
            ("car_evaluation", "car.data", CAR_COLUMNS, "target", ["unacc", "acc"], True),
        ]
        for name, filename, columns, target, values, headerless in specs:
            with self.subTest(dataset=name), tempfile.TemporaryDirectory() as temp:
                source = pd.DataFrame({column: np.arange(40) + i for i, column in enumerate(columns)})
                source[target] = [values[i % 2] for i in range(40)]
                path = Path(temp) / filename
                if path.suffix == ".xlsx":
                    source.to_excel(path, index=False)
                else:
                    source.to_csv(path, index=False, header=not headerless)
                before = path.read_bytes()
                result = load_aqua_dataset(name, temp)
                train, test = train_test_split(np.arange(40), test_size=.15, random_state=1,
                                               shuffle=True, stratify=source[target])
                self.assertEqual(result.classes, tuple(range(len(result.manifest["class_labels"]))))
                self.assertEqual(result.test_ids, tuple(f"{name}/{filename}:row:{i}" for i in test))
                self.assertEqual(result.train_ids, tuple(f"{name}/{filename}:row:{i}" for i in train))
                expected = pd.Index(result.manifest["class_labels"]).get_indexer(source[target].iloc[test])
                np.testing.assert_array_equal(result.y_test, expected)
                self.assertEqual(set(result.train_ids) & set(result.test_ids), set())
                self.assertEqual(result.manifest["source_sha256"][filename], hashlib.sha256(before).hexdigest())
                self.assertEqual(path.read_bytes(), before)
                self.assertEqual(result.X_test.shape[1], len(columns) - (2 if name == "credit_fraud" else 1))

    def test_adult_header_policy_keeps_source_identity(self):
        with tempfile.TemporaryDirectory() as temp:
            train = pd.DataFrame([[i] * 14 + [" <=50K" if i % 2 else " >50K"] for i in range(8)], columns=ADULT_COLUMNS)
            test = pd.DataFrame([[100 + i] * 14 + [" <=50K." if i % 2 else " >50K."] for i in range(4)], columns=ADULT_COLUMNS)
            train.to_csv(Path(temp) / "adult.data", index=False, header=False)
            with (Path(temp) / "adult.test").open("w") as stream:
                stream.write("|1x3 Cross validator\n")
                test.to_csv(stream, index=False, header=False)
            upstream = load_aqua_dataset("adult", temp)
            official = load_aqua_dataset("adult", temp, adult_test_header="official")
            self.assertEqual(upstream.test_ids, official.test_ids[1:])
            np.testing.assert_array_equal(upstream.y_test, official.y_test.iloc[1:])
            pd.testing.assert_frame_equal(upstream.X_test, official.X_test.iloc[1:].reset_index(drop=True))
            self.assertEqual(upstream.train_ids, official.train_ids)
            self.assertEqual(upstream.manifest["split"]["adult_test_header"], "upstream")
            self.assertEqual(official.test_ids[0], "adult/adult.test:row:0")

    def test_fail_closed_source_requirements(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(ValueError):
                load_aqua_dataset("arbitrary", temp)
            with self.assertRaises(FileNotFoundError):
                load_aqua_dataset("compas", temp)
            pd.DataFrame({"Two_yr_Recidivism": [0, 1], "wrong": [0, 0]}).to_csv(Path(temp) / "propublica_data_for_fairml.csv", index=False)
            with self.assertRaisesRegex(ValueError, "schema"):
                load_aqua_dataset("compas", temp)
            with self.assertRaisesRegex(ValueError, "adult_test_header"):
                load_aqua_dataset("adult", temp, adult_test_header="guess")

    def test_duplicate_groups_include_conflicting_labels_and_ignore_index(self):
        X = pd.DataFrame({"a": np.repeat(np.arange(20), 2), "b": ["same"] * 40}, index=[0] * 40)
        y = pd.Series(np.tile([0, 1], 20), index=X.index)
        original = y.copy()
        folds = grouped_oof_folds(X, y, n_splits=4, seed=17)
        self.assertEqual(folds, grouped_oof_folds(X, y, n_splits=4, seed=17))
        self.assertEqual(len(set(folds)), 4)
        for i in range(0, len(X), 2):
            self.assertEqual(folds[i], folds[i + 1])
        pd.testing.assert_series_equal(y, original)
        with self.assertRaises(ValueError):
            grouped_oof_folds(X.iloc[:2], y.iloc[:2], n_splits=3)

    def test_no_oof_training_context_may_lose_a_class(self):
        X = pd.DataFrame({"a": [0, 0, 1, 2, 3, 4]})
        y = pd.Series([1, 1, 0, 0, 0, 0])
        with self.assertRaisesRegex(ValueError, "retain every label"):
            grouped_oof_folds(X, y, n_splits=2)


if __name__ == "__main__":
    unittest.main()
