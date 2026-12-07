"""Leakage and denominator/aggregation contracts for saved-probability replay."""
import copy
import unittest

import numpy as np

from tfm_toolkit.tools.decision.classification_probability_calibration.benchmark import (
    classwise_reliability, metrics, paired_relative, summarize, validate_record,
)


def record():
    return {"backend": "causilo", "dataset": "fixture", "split_id": "fixture/r0f0",
            "regime": "iid", "classes": ["zebra", "ant"],
            "model_fit_ids": [1, 2], "calibration_ids": list(range(100, 228)),
            "test_ids": [300, 301], "p_calibration": [[.75, .25], [.25, .75]] * 64,
            "y_calibration": ["zebra", "ant"] * 64,
            "p_test": [[.8, .2], [.3, .7]], "y_test": ["zebra", "ant"],
            "budgets": {"128": list(range(128)), "full": list(range(128))},
            "budget_exclusions": {"512": "Official train cannot supply 512 held-out rows."},
            "provenance": {"model_version": "fixture", "execution_mode": "saved",
                           "device": "cpu", "job_id": "fixture", "git_commit": "fixture", "seed": 19}}


class SavedProbabilityBenchmarkContracts(unittest.TestCase):
    def test_disjoint_records_validate_and_all_overlap_pairs_fail(self):
        validate_record(record())
        for destination, source in (("model_fit_ids", "test_ids"),
                                    ("model_fit_ids", "calibration_ids"),
                                    ("test_ids", "calibration_ids")):
            fixture = record()
            fixture[destination][0] = fixture[source][0]
            with self.subTest(destination=destination, source=source), self.assertRaisesRegex(ValueError, "disjoint"):
                validate_record(fixture)

    def test_budgets_cannot_silently_omit_or_reset_calibration_rows(self):
        fixture = record()
        fixture.pop("budget_exclusions")
        with self.assertRaisesRegex(ValueError, "budget_exclusions"):
            validate_record(fixture)
        fixture = record()
        fixture["budgets"]["full"] = list(range(1, 128))
        with self.assertRaisesRegex(ValueError, "nested"):
            validate_record(fixture)

    def test_binary_brier_uses_same_sum_definition_as_multiclass(self):
        binary = metrics(np.array([[.8, .2]]), ["a"], ["a", "b"])
        multiclass = metrics(np.array([[.8, .2, 0.]]), ["a"], ["a", "b", "c"])
        self.assertAlmostEqual(binary["brier"], .08)
        self.assertAlmostEqual(binary["brier"], multiclass["brier"])

    def test_reliability_keeps_zero_support_classes_and_endpoint_one(self):
        rows = classwise_reliability(np.array([[1., 0.], [1., 0.]]), ["a", "a"], ["a", "b"])
        self.assertEqual(len(rows), 20)
        first = [r for r in rows if r["class_index"] == 0 and r["count"]]
        self.assertEqual(first[0]["bin"], 9)
        self.assertEqual(first[0]["count"], 2)
        second = [r for r in rows if r["class_index"] == 1 and r["count"]]
        self.assertEqual(second[0]["class_test_support"], 0)
        self.assertEqual(second[0]["observed_frequency"], 0)

    def test_dataset_weighting_is_equal_despite_unequal_split_counts(self):
        rows = []
        for dataset, splits, calibrated in (("many", 10, .5), ("one", 1, 1.5)):
            for split in range(splits):
                for policy, value in (("raw", 1.), ("blend", calibrated)):
                    rows.append({"dataset": dataset, "split_id": str(split), "policy": policy,
                                 "budget": "128", "log_loss": value})
        result = paired_relative(rows, ("blend", "128"), ("raw", "128"), bootstrap=10)
        self.assertAlmostEqual(result["macro_relative_change"], 0)
        self.assertEqual(result["datasets"], 2)
        self.assertEqual(result["splits"], 11)

    def test_near_zero_reference_is_finite(self):
        rows = [{"dataset": "tiny", "split_id": "0", "policy": policy,
                 "budget": "128", "log_loss": value} for policy, value in (("raw", 0.), ("blend", 1e-13))]
        result = paired_relative(rows, ("blend", "128"), ("raw", "128"), bootstrap=10)
        self.assertAlmostEqual(result["macro_relative_change"], .1)

    def test_pilot_and_unreported_backends_cannot_meet_full_criterion(self):
        result = summarize([], [record()], [], bootstrap=10)
        self.assertEqual(result["scope"], "pilot")
        self.assertEqual(result["criterion_status"], "unverified")
        self.assertEqual(result["backends"]["causilo"]["attempted_splits"], 1)
        self.assertEqual(result["backends"]["kumo"]["attempted_splits"], 0)

    def test_duplicate_split_records_rejected(self):
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            summarize([], [record(), copy.deepcopy(record())], [], bootstrap=10)


if __name__ == "__main__":
    unittest.main()
