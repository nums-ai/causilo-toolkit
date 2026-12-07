"""Tiny synthetic tables and mocked public OpenML APIs; no external data calls."""

from copy import deepcopy
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from tfm_toolkit.tools.interpretation.per_prediction_feature_attribution import workload


class WorkloadDimensionTests(unittest.TestCase):
    def setup_task(self, n=98, test_size=None):
        test_size = (n + 2) // 3 if test_size is None else test_size
        frame = pd.DataFrame({"numeric": np.arange(n, dtype=float),
                              "category": pd.Categorical(["a", "b"] * (n // 2) + (["a"] if n % 2 else []))})
        labels = pd.Series(np.arange(n, dtype=float))
        train, test = np.arange(test_size, n)[::-1], np.arange(test_size)[::-1]
        task = SimpleNamespace(target_name="target",
            estimation_procedure={"type": "crossvalidation", "parameters": {"number_folds": "3", "number_repeats": "10"}},
            get_split_dimensions=Mock(return_value=(10, 3, 1)),
            get_train_test_split_indices=Mock(return_value=(train, test)))
        dataset = SimpleNamespace(dataset_id=123, version=4, md5_checksum="verified-task-md5", licence="metadata-license")
        dataset.get_data = Mock(return_value=(frame, labels, [False, True], list(frame.columns)))
        task.get_dataset = Mock(return_value=dataset)
        openml = SimpleNamespace(tasks=SimpleNamespace(get_task=Mock(return_value=task)),
                                 config=SimpleNamespace(set_root_cache_directory=Mock()))
        row = {"task_id_str": "363626", "dataset_name": "synthetic_input", "problem_type": "regression",
               "num_instances": str(float(n)), "num_features": "2",
               "num_instances_train": str(n * 2 / 3), "num_instances_test": str(n / 3)}
        return row, task, dataset, openml, frame, labels, train, test

    def load(self, setup):
        row, task, dataset, openml, frame, labels, train, test = setup
        with patch.dict(sys.modules, {"openml": openml}):
            return workload.load_task(row, cache_directory="/scratch/test-openml")

    def test_fractional_curated_counts_accept_only_balanced_complementary_official_sizes(self):
        for n, test_size in ((98, 33), (98, 32), (97, 33), (97, 32), (96, 32)):
            with self.subTest(n=n, test_size=test_size):
                setup = self.setup_task(n, test_size)
                row, task, dataset, openml, frame, labels, train, test = setup
                context, target, donors, queries, metadata = self.load(setup)
                self.assertEqual(len(context), n - test_size)
                self.assertEqual(len(target), len(context))
                self.assertEqual(donors.shape, (32, 2))
                self.assertEqual(queries.shape, (32, 2))
                self.assertEqual(context.index.tolist(), train.tolist())
                self.assertTrue(frame.dtypes.equals(donors.dtypes))
                self.assertTrue(frame.dtypes.equals(queries.dtypes))
                task.get_train_test_split_indices.assert_called_once_with(repeat=0, fold=0, sample=0)
                openml.tasks.get_task.assert_called_once_with(363626, download_data=False)
                dataset.get_data.assert_called_once_with(dataset_format="dataframe", target="target")
                self.assertEqual(metadata["split_sha256"], workload.split_hash(train, test))
                self.assertEqual(metadata["dimension_validation"]["actual_test_rows"], test_size)
                self.assertEqual(metadata["dimension_validation"]["manifest_test_average"], n / 3)
                self.assertIn("tabarena_v0pt1.py#L62-L100", metadata["dimension_validation"]["manifest_count_source"])
                self.assertEqual(metadata["dimension_validation"]["split_dimensions"], {"repeats": 10, "folds": 3, "samples": 1})
                rng = np.random.default_rng(np.random.SeedSequence([42, 363626, 0]))
                expected = train[rng.choice(len(train), 32, replace=False)].tolist()
                self.assertEqual(metadata["donor_indices"], expected)
                self.assertEqual(donors.index.tolist(), expected)

    def test_invalid_index_vectors_cannot_be_rounded_deduplicated_or_resplit(self):
        modifications = [
            lambda train, test: (train.astype(float), test),
            lambda train, test: (train, test.astype(bool)),
            lambda train, test: (train.reshape(-1, 1), test),
            lambda train, test: (np.r_[train[:-1], train[0]], test),
            lambda train, test: (train, np.r_[test[:-1], train[0]]),
            lambda train, test: (train, np.r_[test[:-1], 98]),
            lambda train, test: (train[:-1], test),
        ]
        for change in modifications:
            setup = self.setup_task()
            train, test = change(setup[6].copy(), setup[7].copy())
            setup[1].get_train_test_split_indices.return_value = (train, test)
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "dimension validation failed.*expected=.*observed="):
                self.load(setup)
            setup[1].get_train_test_split_indices.assert_called_once_with(repeat=0, fold=0, sample=0)

    def test_complete_but_unbalanced_partition_and_small_sample_are_rejected(self):
        for test_size, reason in ((34, "balanced3-fold"), (31, "32 distinct")):
            setup = self.setup_task(test_size=test_size)
            with self.subTest(test_size=test_size), self.assertRaisesRegex(ValueError, reason):
                self.load(setup)

    def test_raw_total_feature_and_average_mismatches_are_diagnostic(self):
        for field, value, reason in (("num_instances", "99", "raw total"),
                                      ("num_features", "3", "original feature"),
                                      ("num_instances_train", "65", "split averages"),
                                      ("num_instances_test", "32", "split averages")):
            setup = self.setup_task(); setup[0][field] = value
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, reason) as error:
                self.load(setup)
            message = str(error.exception)
            self.assertIn('"num_instances": 98', message)
            self.assertIn('"num_instances_train": 65', message)
            self.assertIn('"num_instances_test": 33', message)

    def test_only_declared_actual_three_fold_cv_and_sample0_container_are_accepted(self):
        for procedure, dimensions in (({"type": "holdout", "parameters": {"number_folds": "3"}}, (10, 3, 1)),
                    ({"type": "crossvalidation", "parameters": {"number_folds": "2"}}, (10, 3, 1)),
                    ({"type": "crossvalidation", "parameters": {"number_folds": "3"}}, (10, 2, 1)),
                    ({"type": "crossvalidation", "parameters": {"number_folds": "3"}}, (10, 3, 0)),
                    ({"type": "crossvalidation", "parameters": {"number_folds": "3"}}, (10, 3, 2))):
            setup = self.setup_task(); setup[1].estimation_procedure = procedure
            setup[1].get_split_dimensions.return_value = dimensions
            with self.subTest(procedure=procedure, dimensions=dimensions), self.assertRaisesRegex(ValueError, "three-fold crossvalidation"):
                self.load(setup)
        setup = self.setup_task(); setup[1].get_split_dimensions.return_value = (1, 3, 1)
        self.load(setup)  # Repeat0 remains valid; there is no one-repeat restriction.

    def test_original_constant_columns_and_missing_targets_are_preserved_for_backend_handling(self):
        setup = self.setup_task()
        row, task, dataset, openml, frame, labels, train, test = setup
        frame["constant"] = 1.
        row["num_features"] = "3"
        labels.iloc[-1] = np.nan
        dataset.get_data.return_value = (frame, labels, [False, True, False], list(frame.columns))
        context, target, donors, queries, metadata = self.load(setup)
        self.assertEqual(context.columns.tolist(), ["numeric", "category", "constant"])
        self.assertEqual(donors.columns.tolist(), frame.columns.tolist())
        self.assertEqual(queries.columns.tolist(), frame.columns.tolist())
        self.assertTrue(target.isna().any())
        self.assertEqual(metadata["target_missing_values"], 1)
        self.assertEqual(metadata["original_columns"], frame.columns.tolist())
        self.assertEqual(metadata["target_unique_non_missing"], 97)

    def test_target_alignment_is_checked_without_changing_labels(self):
        setup = self.setup_task()
        frame, labels = setup[4], setup[5].set_axis(range(1, 99))
        setup[2].get_data.return_value = (frame, labels, [False, True], list(frame.columns))
        with self.assertRaisesRegex(ValueError, "aligned to all raw rows"):
            self.load(setup)


if __name__ == "__main__":
    unittest.main()
