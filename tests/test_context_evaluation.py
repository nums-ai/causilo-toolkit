"""Statistics tests: uneven split counts, failures, and coverage gate."""
import unittest
import numpy as np
import pandas as pd

from tfm_toolkit.tools.context.per_query_context_selection.evaluate import evaluate, paired_ratio


class EvaluationTests(unittest.TestCase):
    def test_equal_dataset_weight_not_equal_split_weight(self):
        rows = pd.DataFrame({"dataset": ["a"] * 10 + ["b"], "candidate_error": [2.] * 10 + [.5],
                             "global_error": [1.] * 11})
        result = paired_ratio(rows, "candidate_error", "global_error", bootstraps=1000)
        self.assertAlmostEqual(result["ratio"], 1.)
        self.assertEqual(result["datasets"], 2)
        self.assertEqual(result["splits"], 11)

    def test_failure_and_missing_partition_cannot_pass(self):
        # Generated structural fixture, not benchmark evidence.
        manifest = pd.DataFrame({"dataset": [f"task-{i % 142}" for i in range(2000)],
                                 "split_id": range(2000), "train_row_sha256": "train", "test_row_sha256": "test"})
        measurements = manifest.copy().assign(backend="fixture", mode="light", k=1024, status="ok",
            eligible_rows=8192, candidate_error=.8, global_error=1., baseline_error=1.,
            candidate_p95_ms=.5, global_p95_ms=1., query_requests=30)
        passed = evaluate(manifest, measurements)["reports"][0]
        self.assertTrue(passed["numerical_gate_pass"])
        self.assertFalse(evaluate(manifest, measurements)["overall_success_verified"])
        measurements.loc[0, "status"] = "oom"
        self.assertFalse(evaluate(manifest, measurements)["reports"][0]["numerical_gate_pass"])
        self.assertFalse(evaluate(manifest, measurements.iloc[1:])["reports"][0]["numerical_gate_pass"])

    def test_invalid_measurements_rejected(self):
        for value in (np.nan, -1, np.inf):
            with self.assertRaises(ValueError):
                paired_ratio(pd.DataFrame({"dataset": ["a"], "a": [value], "b": [1.]}), "a", "b")


if __name__ == "__main__":
    unittest.main()
