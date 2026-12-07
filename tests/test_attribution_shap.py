"""Pinned SHAP integration contracts on tiny offline games."""

import unittest
from importlib.metadata import PackageNotFoundError, version

import numpy as np
import pandas as pd

from tfm_toolkit.tools.interpretation.per_prediction_feature_attribution import ExactShapley
from tfm_toolkit.tools.interpretation.per_prediction_feature_attribution.shap_baseline import run_shap


try:
    HAS_SHAP = version("shap") == "0.54.1"
except PackageNotFoundError:
    HAS_SHAP = False


@unittest.skipUnless(HAS_SHAP, "optional baseline requires shap==0.54.1")
class DirectShapTests(unittest.TestCase):
    def compare(self, background, query, predict, budget=129):
        oracle = ExactShapley(predict, background).explain(query)
        values, baseline, requests, rows, elapsed = run_shap(
            predict, background, query, budget, 128, 42)
        np.testing.assert_allclose(values, oracle.values, atol=1e-12, rtol=1e-12)
        self.assertAlmostEqual(baseline, oracle.baseline)
        self.assertGreater(requests, 0)
        self.assertGreaterEqual(elapsed, 0)
        return values, baseline, requests, rows

    def test_categorical_missing_and_extension_dtypes_preserve_the_exact_game(self):
        background = pd.DataFrame({
            "x": pd.Series([1., np.nan, 2., 3.], dtype="Float64"),
            "category": pd.Categorical(["a", "b", None, "a"], categories=["a", "b"]),
            "integer": pd.Series([1, None, 3, 4], dtype="Int64")})
        query = background.iloc[[1]].copy()
        observed = []

        def predict(frame):
            observed.append(frame.dtypes.copy())
            return (frame.x.fillna(0).astype(float)
                    + 2 * (frame.category == "b").astype(float)
                    + .5 * frame.integer.fillna(0).astype(float))

        self.compare(background, query, predict)
        for dtypes in observed:
            pd.testing.assert_series_equal(dtypes, background.dtypes)

    def test_pairwise_interaction_is_exact(self):
        background = pd.DataFrame({"x": [0., 1., 2., 3.], "y": [1., 0., 2., 4.]})
        query = background.iloc[[3]]
        self.compare(background, query, lambda frame: frame.x * frame.y)

    def test_invariant_rows_reduce_scored_rows(self):
        background = pd.DataFrame({"x": [0., 0., 1., 1.]})
        query = background.iloc[[0]]
        result = self.compare(background, query, lambda frame: frame.x, budget=3)
        # Empty, present, empty: baseline 4 rows plus only the two changed
        # donors in each direction, instead of 3 * 4 raw rows.
        self.assertEqual(result[3], 8)

    def test_invariant_columns_are_not_permuted_and_zero_game_stays_finite(self):
        background = pd.DataFrame({"x": [0., 1., 2., 3.], "fixed": [7.] * 4})
        query = background.iloc[[0]]
        values, _, _, rows = self.compare(background, query,
                                          lambda frame: frame.x + frame.fixed, budget=3)
        self.assertEqual(values[1], 0)
        self.assertEqual(rows, 10)
        identical = background.iloc[[0, 0, 0, 0]].reset_index(drop=True)
        values, _, _, rows, _ = run_shap(lambda frame: frame.x + frame.fixed,
                                         identical, query, 5, 128, 42)
        np.testing.assert_array_equal(values, [0., 0.])
        self.assertEqual(rows, 4)

    def test_dtype_mismatch_and_invalid_output_fail_explicitly(self):
        background = pd.DataFrame({"x": [1., 2.]})
        with self.assertRaisesRegex(ValueError, "dtypes"):
            run_shap(lambda frame: frame.x, background,
                     background.iloc[[0]].astype(int), 5, 128, 42)
        for bad in (lambda frame: np.zeros(len(frame)),
                    lambda frame: pd.Series(np.nan, index=frame.index),
                    lambda frame: pd.Series(0., index=frame.index + 99)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                run_shap(bad, background, background.iloc[[0]], 5, 128, 42)


if __name__ == "__main__":
    unittest.main()
