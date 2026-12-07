"""Adversarial train-only, group, time, and nested-budget planner contracts."""
import unittest

import numpy as np
import pandas as pd

from tfm_toolkit.tools.decision.classification_probability_calibration.partition import make_calibration_plan


class CalibrationPartitionContracts(unittest.TestCase):
    def assert_partition(self, plan):
        fit, calibration, test = (set(plan[key]) for key in ("model_fit_ids", "calibration_ids", "test_ids"))
        self.assertTrue(fit and calibration and test)
        self.assertFalse(fit & calibration or fit & test or calibration & test)
        self.assertEqual(fit | calibration, set(plan["official_train_ids"]))
        previous = set()
        for budget in ("128", "512", "full"):
            if budget not in plan["budgets"]:
                self.assertIn(budget, plan["budget_exclusions"])
                continue
            positions = plan["budgets"][budget]
            self.assertTrue(previous.issubset(set(positions)))
            self.assertEqual(len(positions), len(set(positions)))
            previous = set(positions)
        self.assertEqual(set(plan["budgets"]["full"]), set(range(len(calibration))))

    def test_iid_is_deterministic_and_never_requires_test_labels(self):
        train, test = list(range(2200)), list(range(3000, 3010))
        labels = pd.Series(["a", "b", "c", "c"] * 550, index=train)
        plan = make_calibration_plan(train, test, labels)
        self.assertEqual(plan, make_calibration_plan(train, test, labels))
        self.assert_partition(plan)
        self.assertEqual(len(plan["calibration_ids"]), 550)
        self.assertEqual(len(plan["budgets"]["128"]), 128)
        self.assertEqual(len(plan["budgets"]["512"]), 512)
        for budget in ("128", "512"):
            counts = labels.loc[np.array(plan["calibration_ids"])[plan["budgets"][budget]]].value_counts()
            expected = np.array([.25, .25, .5]) * int(budget)
            np.testing.assert_allclose(counts.reindex(["a", "b", "c"]), expected, atol=1)
        changed_test_labels = pd.concat([labels, pd.Series("unused", index=test)])
        self.assertEqual(plan, make_calibration_plan(train, test, changed_test_labels))
        missing_test_labels = pd.concat([labels, pd.Series(np.nan, index=test)])
        self.assertEqual(plan, make_calibration_plan(train, test, missing_test_labels))
        self.assertNotEqual(plan["calibration_ids"], make_calibration_plan(train, test, labels, seed=20)["calibration_ids"])

    def test_iid_singleton_class_stays_in_base_and_missing_calibration_class_is_not_repaired(self):
        labels = pd.Series(["common"] * 7 + ["rare"], index=list("abcdefgh"))
        plan = make_calibration_plan(labels.index, ["test"], labels, pool_fraction=.9)
        self.assert_partition(plan)
        self.assertIn("h", plan["model_fit_ids"])
        self.assertEqual(labels.loc[plan["calibration_ids"]].unique().tolist(), ["common"])
        self.assertIn("128", plan["budget_exclusions"])
        self.assertEqual(len(plan["model_fit_ids"]), 2)

    def test_no_pool_is_reported_instead_of_leaking_a_singleton_class(self):
        labels = pd.Series(["a", "b"], index=[0, 1])
        with self.assertRaisesRegex(ValueError, "retaining every class"):
            make_calibration_plan([0, 1], [2], labels)

    def test_grouped_reserves_intact_disjoint_groups_and_safe_folds(self):
        train, test = list(range(1200)), list(range(2000, 2100))
        labels = pd.Series(["a", "b"] * 600, index=train)
        groups = pd.Series(np.repeat(np.arange(13), 100), index=train + test)
        plan = make_calibration_plan(train, test, labels, regime="grouped", groups=groups)
        self.assert_partition(plan)
        self.assertEqual(len(plan["calibration_ids"]), 300)
        self.assertEqual(len(plan["budgets"]["128"]), 100)
        self.assertNotIn("512", plan["budgets"])
        self.assertIn("fewer than 512", plan["budget_exclusions"]["512"])
        fit_groups = set(groups.loc[plan["model_fit_ids"]])
        cal_groups = groups.loc[plan["calibration_ids"]]
        self.assertFalse(fit_groups & set(cal_groups))
        for selected in plan["budgets"].values():
            selected_groups = cal_groups.iloc[selected]
            for group in selected_groups.unique():
                self.assertEqual((selected_groups == group).sum(), (cal_groups == group).sum())
        self.assertNotIn("128", plan["selection_folds"])
        self.assertEqual(len(plan["selection_folds"]["full"]), 3)
        for fold in plan["selection_folds"]["full"]:
            self.assertFalse(set(cal_groups.iloc[fold["train"]]) & set(cal_groups.iloc[fold["valid"]]))
            counts = labels.loc[np.array(plan["calibration_ids"])[fold["train"]]].value_counts()
            self.assertGreaterEqual(counts.reindex(["a", "b"], fill_value=0).min(), 2)

    def test_official_group_overlap_is_rejected(self):
        labels = pd.Series(["a", "b"] * 4, index=range(8))
        groups = pd.Series([0, 0, 1, 1, 2, 2, 3, 3, 0], index=range(9))
        with self.assertRaisesRegex(ValueError, "groups must be disjoint"):
            make_calibration_plan(range(8), [8], labels, regime="grouped", groups=groups)

    def test_group_selection_does_not_repair_calibration_support_with_test_labels(self):
        train, test = list(range(24)), [24]
        labels = pd.Series(["common"] * 23 + ["rare"], index=train)
        groups = pd.Series(np.repeat(range(6), 4).tolist() + [6], index=train + test)
        plan = make_calibration_plan(train, test, labels, regime="grouped", groups=groups, pool_fraction=.5)
        self.assert_partition(plan)
        self.assertFalse(plan["selection_folds"])

    def test_group_larger_than_budget_is_explicitly_ineligible(self):
        train, test = list(range(600)), [600]
        labels = pd.Series(["a", "b"] * 300, index=train)
        groups = pd.Series(np.repeat([0, 1, 2], 200).tolist() + [3], index=train + test)
        plan = make_calibration_plan(train, test, labels, regime="grouped", groups=groups)
        self.assertNotIn("128", plan["budgets"])
        self.assertIn("first block has 200", plan["budget_exclusions"]["128"])

    def test_temporal_reservation_budgets_and_folds_keep_whole_timestamp_blocks(self):
        train, test = list(range(2400)), list(range(3000, 3020))
        labels = pd.Series(["a", "b"] * 1200, index=train)
        times = pd.Series(np.repeat(range(121), 20), index=train + test)
        # Scrambled official order must not become inferred chronology.
        reversed_train = train[::-1]
        plan = make_calibration_plan(reversed_train, test, labels, regime="temporal", times=times)
        self.assert_partition(plan)
        self.assertEqual(len(plan["calibration_ids"]), 600)
        cal_times = times.loc[plan["calibration_ids"]]
        self.assertTrue(cal_times.is_monotonic_increasing)
        self.assertLess(times.loc[plan["model_fit_ids"]].max(), cal_times.min())
        self.assertEqual(len(plan["budgets"]["128"]), 120)
        self.assertEqual(len(plan["budgets"]["512"]), 500)
        for selected in plan["budgets"].values():
            self.assertEqual(selected, list(range(len(selected))))
            if len(selected) < len(cal_times):
                self.assertLess(cal_times.iloc[len(selected)-1], cal_times.iloc[len(selected)])
        for budget, folds in plan["selection_folds"].items():
            selected_times = cal_times.iloc[plan["budgets"][budget]]
            self.assertLessEqual(len(folds), 3)
            for fold in folds:
                self.assertLess(selected_times.iloc[fold["train"]].max(), selected_times.iloc[fold["valid"]].min())

    def test_official_temporal_tie_at_test_boundary_is_rejected(self):
        labels = pd.Series(["a", "b"] * 4, index=range(8))
        times = pd.Series(range(8), index=range(8))
        times.loc[8] = 7
        with self.assertRaisesRegex(ValueError, "strictly before"):
            make_calibration_plan(range(8), [8], labels, regime="temporal", times=times)

    def test_temporal_timezone_normalization_prevents_boundary_leakage(self):
        labels = pd.Series(["a", "b"], index=[0, 1])
        times = pd.Series(["2026-01-01T00:00:00Z", "2026-01-01T01:00:00Z",
                           "2026-01-01T10:00:00+09:00"], index=[0, 1, 2])
        with self.assertRaisesRegex(ValueError, "strictly before"):
            make_calibration_plan([0, 1], [2], labels, regime="temporal", times=times)

    def test_temporal_unsupported_folds_are_omitted_without_moving_rows(self):
        train, test = list(range(16)), [16]
        labels = pd.Series(["a"] * 15 + ["rare"], index=train)
        times = pd.Series(range(17), index=train + test)
        plan = make_calibration_plan(train, test, labels, regime="temporal", times=times)
        self.assertEqual(plan["calibration_ids"], [12, 13, 14, 15])
        self.assertFalse(plan["selection_folds"])

    def test_temporal_cv_skips_unsupported_early_fold_but_keeps_later_supported_folds(self):
        train, test = list(range(80)), [80, 81]
        labels = pd.Series(["a", "b"] * 30 + ["a"] * 4 + ["a", "b"] * 8, index=train)
        times = pd.Series(np.repeat(range(41), 2), index=train + test)
        plan = make_calibration_plan(train, test, labels, regime="temporal", times=times)
        self.assertEqual(plan["calibration_ids"], list(range(60, 80)))
        self.assertEqual(len(plan["selection_folds"]["full"]), 2)
        for fold in plan["selection_folds"]["full"]:
            training_ids = np.array(plan["calibration_ids"])[fold["train"]]
            counts = labels.loc[training_ids].value_counts()
            self.assertGreaterEqual(counts.reindex(["a", "b"], fill_value=0).min(), 2)

    def test_reservation_ties_choose_smaller_pool_and_do_not_invent_a_128_cohort(self):
        train, test = list(range(600)), [600]
        labels = pd.Series(["a", "b"] * 300, index=train)
        metadata = pd.Series(np.repeat(range(6), 100).tolist() + [6], index=train + test)
        for regime, keyword in (("grouped", "groups"), ("temporal", "times")):
            plan = make_calibration_plan(train, test, labels, regime=regime, **{keyword: metadata})
            self.assertEqual(len(plan["calibration_ids"]), 100)
            self.assertNotIn("128", plan["budgets"])
            self.assertIn("fewer than 128", plan["budget_exclusions"]["128"])

    def test_metadata_is_required_and_single_block_is_not_silently_split(self):
        labels = pd.Series(["a", "b"] * 4, index=range(8))
        for regime, metadata in (("grouped", {"groups": pd.Series([0]*8+[1], index=range(9))}),
                                 ("temporal", {"times": pd.Series([0]*8+[1], index=range(9))})):
            with self.subTest(regime=regime), self.assertRaisesRegex(ValueError, "at least two|At least two"):
                make_calibration_plan(range(8), [8], labels, regime=regime, **metadata)
            with self.subTest(regime=regime), self.assertRaisesRegex(ValueError, "must be a Series"):
                make_calibration_plan(range(8), [8], labels, regime=regime)

    def test_invalid_fraction_and_nondeterministic_seed_are_rejected(self):
        labels = pd.Series(["a", "b"] * 4, index=range(8))
        for fraction in (0, 1, np.nan, True, ".25"):
            with self.subTest(fraction=fraction), self.assertRaisesRegex(ValueError, "pool_fraction"):
                make_calibration_plan(range(8), [8], labels, pool_fraction=fraction)
        for seed in (None, True, -1, 1.5):
            with self.subTest(seed=seed), self.assertRaisesRegex(ValueError, "seed"):
                make_calibration_plan(range(8), [8], labels, seed=seed)


if __name__ == "__main__":
    unittest.main()
