import unittest
import numpy as np
import pandas as pd

from tfm_toolkit import Predictor
from tfm_toolkit.tools.context.per_query_context_selection.example import ContextMean
from tfm_toolkit.tools.decision.regression_prediction_intervals import RegressionIntervals, conformal_radius


class IntervalTests(unittest.TestCase):
    def setUp(self):
        self.X = pd.DataFrame({"x": np.arange(100)}, index=np.arange(100))
        self.y = pd.Series(np.arange(100), index=self.X.index, dtype=float)
        self.predictor = Predictor(backend=ContextMean()).fit(self.X.iloc[:10], self.y.iloc[:10])

    def test_order_statistic_and_insufficient_support(self):
        self.assertEqual(conformal_radius(np.arange(1, 10)), 9)
        self.assertEqual(conformal_radius(np.arange(1, 101)), 91)
        for values in ([], np.arange(8), [np.nan] * 10):
            with self.assertRaises(ValueError):
                conformal_radius(values)

    def test_point_intervals_preserve_order_and_duplicate_indices(self):
        tool = RegressionIntervals(self.predictor).calibrate(self.X, self.y)
        query = self.X.iloc[[8, 2, 8]]
        result = tool.predict(query)
        self.assertEqual(result.index.tolist(), [8, 2, 8])
        self.assertEqual(result.lower.tolist(), [-81.0] * 3)
        self.assertEqual(result.upper.tolist(), [90.0] * 3)

    def test_invalid_inputs_and_missing_calibration(self):
        tool = RegressionIntervals(self.predictor)
        with self.assertRaisesRegex(ValueError, "calibrate"):
            tool.predict(self.X)
        with self.assertRaisesRegex(ValueError, "aligned"):
            tool.calibrate(self.X, self.y.iloc[::-1])
        for coverage in (0, 1, True, np.nan):
            with self.assertRaises(ValueError):
                RegressionIntervals(self.predictor, coverage=coverage)

    def test_cqr_negative_correction_and_crossing_rejection(self):
        def bands(X):
            return pd.DataFrame({"lower": -np.ones(len(X)), "upper": np.ones(len(X))}, index=X.index)
        tool = RegressionIntervals(self.predictor, quantiles=bands).calibrate(self.X, self.y * 0)
        result = tool.predict(self.X)
        np.testing.assert_array_equal(result.to_numpy(), np.zeros((100, 2)))
        with self.assertRaisesRegex(ValueError, "cross"):
            RegressionIntervals(self.predictor, quantiles=lambda X: bands(X).rename(columns={"lower": "upper", "upper": "lower"})[["lower", "upper"]]).calibrate(self.X, self.y)

    def test_fixture_coverage_on_exchangeable_gaussian_rows(self):
        rng = np.random.default_rng(9841)
        X = pd.DataFrame({"x": np.zeros(3000)})
        y = pd.Series(rng.normal(size=3000))
        tool = RegressionIntervals(self.predictor).calibrate(X.iloc[:1000], y.iloc[:1000])
        bands = tool.predict(X.iloc[1000:])
        covered = (y.iloc[1000:] >= bands.lower) & (y.iloc[1000:] <= bands.upper)
        self.assertTrue(0.87 <= covered.mean() <= 0.93)


if __name__ == "__main__":
    unittest.main()
