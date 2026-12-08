"""Small saved-output fixtures; no real-model or live coherence claim."""

import unittest

import numpy as np
import pandas as pd

from tfm_toolkit.tools.decision.regression_prediction_intervals.benchmark import evaluate


def fixture():
    base = pd.DataFrame({
        "partition": ["proper_train"]*20+["calibration"]*50+["test"]*5,
        "y": list(np.arange(20.))+list(np.arange(500., 550.))+[455., 500., 545., 454., 546.],
        "prediction": 500., "lower": 50., "median": 500., "upper": 950.,
    })
    columns = [f"q{i:03d}" for i in range(1, 1000)]
    grid = pd.DataFrame(np.tile(np.arange(1., 1000.), (len(base), 1)), columns=columns)
    return pd.concat([base, grid], axis=1)


def without_grid(frame):
    return frame[[c for c in frame.columns if not c.startswith("q")]]


class NestedBenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import mapie
        except ImportError:
            raise unittest.SkipTest("MAPIE 1.6.0 required for saved-output comparator contracts.")
        if mapie.__version__ != "1.6.0":
            raise unittest.SkipTest("MAPIE 1.6.0 required for saved-output comparator contracts.")

    def assert_other_routes_unchanged(self, frame, result):
        baseline = evaluate(without_grid(frame))
        for section in ("results", "diagnostic_operating_grid", "slices", "matched_coverage_width_diagnostic"):
            self.assertEqual({k: v for k, v in result[section].items() if k != "native_nested"},
                             baseline[section])
        self.assertEqual(result["scale"], baseline["scale"])
        self.assertNotIn("rejected", result["results"]["point"]["tool"])
        self.assertNotIn("rejected", result["results"]["cqr"]["tool"])

    def assert_nested_rejected_only(self, frame, message):
        result = evaluate(frame)
        nested = result["results"]["native_nested"]
        self.assertIn(message, nested["rejected"])
        self.assertNotIn("tool", nested)
        self.assertTrue(all("rejected" in point for point in result["diagnostic_operating_grid"]["native_nested"]))
        self.assertEqual(result["slices"]["native_nested"], {})
        self.assertIn("unavailable", result["matched_coverage_width_diagnostic"]["native_nested"])
        self.assert_other_routes_unchanged(frame, result)

    def test_known_rank_grid_slices_and_other_route_results(self):
        frame = fixture()
        result = evaluate(frame)
        nested = result["results"]["native_nested"]
        self.assertEqual(nested["selected_k"], 45)
        self.assertEqual(nested["calibration_rank"], 46)
        self.assertEqual(nested["calibration_size"], 50)
        self.assertEqual(nested["tool"]["coverage"], .6)
        self.assertAlmostEqual(nested["tool"]["scaled_width"], 90/9.5)
        self.assertAlmostEqual(nested["tool"]["scaled_interval_score"], 98/9.5)
        self.assertEqual(nested["nominal_coverage"], .9)
        points = result["diagnostic_operating_grid"]["native_nested"]
        self.assertEqual([p["nominal"] for p in points], [.8, .85, .875, .9, .925, .95])
        self.assertEqual([p["selected_k"] for p in points], [40, 43, 44, 45, 47, 48])
        self.assertEqual(result["slices"]["native_nested"]["predicted_range"]["quartiles"][-1]["rows"], 5)
        self.assertTrue(result["matched_coverage_width_diagnostic"]["native_nested"]["interpolated"])
        self.assertEqual(nested["coherence_check"]["relative_tolerance"], 0)
        self.assertIn("not established", nested["coherence_check"]["live_backend_coherence"])
        self.assert_other_routes_unchanged(frame, result)

    def test_no_grid_keeps_existing_routes_only(self):
        result = evaluate(without_grid(fixture()))
        for section in ("results", "diagnostic_operating_grid", "slices", "matched_coverage_width_diagnostic"):
            self.assertNotIn("native_nested", result[section])

    def test_partial_and_unexpected_grid_columns_reject_only_nested(self):
        self.assert_nested_rejected_only(fixture().drop(columns="q123"), "complete unique")
        frame = without_grid(fixture())
        frame["q500"] = 500.
        self.assert_nested_rejected_only(frame, "complete unique")
        frame = fixture()
        frame["q000"] = 0.
        self.assert_nested_rejected_only(frame, "complete unique")
        frame = fixture()
        self.assert_nested_rejected_only(pd.concat([frame, frame[["q123"]]], axis=1), "complete unique")

    def test_interior_crossing_on_proper_train_row_is_not_hidden_by_query_pair(self):
        frame = fixture()
        frame.loc[0, "q100"] = 300.
        self.assert_nested_rejected_only(frame, "monotone across all saved rows")

    def test_nonfinite_and_nonnumeric_interior_grid_values_reject_only_nested(self):
        for value in (np.nan, np.inf):
            frame = fixture()
            frame.loc[0, "q123"] = value
            self.assert_nested_rejected_only(frame, "finite real numeric")
        frame = fixture()
        frame["q123"] = frame.q123.astype(str)
        self.assert_nested_rejected_only(frame, "finite real numeric")

    def test_saved_native_agreement_uses_frozen_proper_train_scale_tolerance(self):
        for column in ("q050", "q500", "q950"):
            frame = fixture()
            frame.loc[0, column] += 2*9.5e-6
            self.assert_nested_rejected_only(frame, "coherence mismatch")
        frame = fixture()
        frame["q050"] += .5*9.5e-6
        result = evaluate(frame)
        self.assertIn("tool", result["results"]["native_nested"])
        self.assertAlmostEqual(result["results"]["native_nested"]["coherence_check"]["absolute_tolerance"], 9.5e-6)

    def test_unbounded_support_rejection_preserves_finite_baselines(self):
        frame = fixture()
        frame.loc[frame.partition == "calibration", "y"] = 1000.
        self.assert_nested_rejected_only(frame, "sentinel 500")

    def test_grid_without_separate_native_outputs_still_supports_nested(self):
        frame = fixture().drop(columns=["lower", "median", "upper"])
        result = evaluate(frame)
        self.assertEqual(result["results"]["native_nested"]["selected_k"], 45)
        self.assertEqual(result["results"]["native_nested"]["coherence_check"]["native_columns"], [])
        self.assertNotIn("cqr", result["results"])


if __name__ == "__main__":
    unittest.main()
