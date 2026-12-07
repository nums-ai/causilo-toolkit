import unittest

from tfm_toolkit.tools.interpretation.per_prediction_feature_attribution.evaluation import compare, operating_points, reference_agreement


def record(dataset, method, error=0., elapsed=10., repeat=0):
    return {"dataset": dataset, "backend": "demo", "method": method, "budget": 128,
            "query": 0, "repeat": repeat, "normalized_l1": error, "absolute_l1": error,
            "near_zero": False, "top3_ndcg": 1., "elapsed_ms": elapsed,
            "requests": 1, "scored_rows": 32, "residual": 0.}


class EvaluationTest(unittest.TestCase):
    def test_dataset_balance(self):
        rows = [record("large", "shap", error=.3, repeat=i) for i in range(100)]
        rows += [record("small1", "shap"), record("small2", "shap")]
        point = operating_points(rows)[0]
        self.assertEqual(point["median_normalized_l1"], 0.)

    def test_latency_against_fastest_qualifying_and_best_fidelity(self):
        points = operating_points([record("a", "shap", error=.01, elapsed=10.),
                                   record("a", "shapiq", error=.02, elapsed=8.),
                                   record("a", "permutation", error=.025, elapsed=5.)])
        result = compare(points, "demo")
        self.assertTrue(result["passed"])
        self.assertEqual(result["baseline_method"], "shapiq")
        self.assertAlmostEqual(result["latency_reduction"], .375)

    def test_guardrail_and_missing_pairs(self):
        points = operating_points([record("a", "shap"),
                                   record("a", "permutation", error=.03, elapsed=1.)])
        self.assertEqual(compare(points, "demo")["reason"], "no_candidate_meets_fidelity_guardrail")
        points = operating_points([record("a", "shap"), record("b", "permutation")])
        self.assertEqual(compare(points, "demo")["reason"], "unpaired_coverage")

    def test_reference_convergence_retains_failure(self):
        self.assertTrue(reference_agreement([[1., 0.]] * 3)["converged"])
        self.assertFalse(reference_agreement([[1., 0.], [0., 1.], [1., 0.]])["converged"])
        self.assertFalse(reference_agreement([[1., 0.]])["converged"])

    def test_exact_and_nonconverged_full_width_are_not_combined(self):
        exact = record("a", "shap")
        wide = {**record("wide", "shap", error=.2), "audit": "full_width"}
        missing = {"dataset": "wide", "backend": "demo", "method": "shap", "budget": 128,
                   "query": 1, "repeat": 0, "audit": "full_width", "reference_converged": False,
                   "elapsed_ms": 20., "requests": 1, "scored_rows": 32, "residual": 0.}
        points = operating_points([exact, wide, missing])
        self.assertEqual(len(points), 2)
        exact_point = next(p for p in points if p["audit"] == "exact")
        wide_point = next(p for p in points if p["audit"] == "full_width")
        self.assertTrue(exact_point["qualifying"])
        self.assertFalse(wide_point["qualifying"])
        self.assertEqual(wide_point["scored_requests"], 1)
        self.assertEqual(wide_point["unscored_requests"], 1)
        self.assertEqual(wide_point["median_normalized_l1"], .2)

    def test_manifest_required_coverage_rejects_passing_pilot(self):
        points = operating_points([record("a", "shap"), record("a", "permutation", elapsed=1.)])
        self.assertTrue(compare(points, "demo")["passed"])
        full = [("a", 0, 0), ("a", 1, 0)]
        self.assertFalse(compare(points, "demo", required_coverage=full)["passed"])

    def test_ndcg_gate_uses_dataset_balanced_mean_not_only_median(self):
        rows = [record("a", "shap", repeat=i) for i in range(3)]
        rows[0]["top3_ndcg"] = 0.
        point = operating_points(rows)[0]
        self.assertEqual(point["median_top3_ndcg"], 1.)
        self.assertAlmostEqual(point["mean_top3_ndcg"], 2 / 3)
        self.assertFalse(point["qualifying"])


if __name__ == "__main__":
    unittest.main()
