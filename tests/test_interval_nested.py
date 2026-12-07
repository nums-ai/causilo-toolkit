import unittest

import numpy as np
import pandas as pd

from tfm_toolkit.tools.decision.regression_prediction_intervals.nested import NestedQuantileIntervals


class NestedIntervalTests(unittest.TestCase):
    def setUp(self):
        self.X = pd.DataFrame({"x": np.arange(9)}, index=list("abcdefghi"))
        self.calls = []

    def quantiles(self, X, levels):
        self.calls.append(list(levels))
        return pd.DataFrame(np.tile(np.asarray(levels)*1000, (len(X), 1)),
                            columns=levels, index=X.index)

    def calibrate(self, labels, callback=None):
        return NestedQuantileIntervals(callback or self.quantiles).calibrate(
            self.X, pd.Series(labels, index=self.X.index))

    def test_closed_boundaries_and_exact_finite_rank(self):
        tool = self.calibrate([500, 499, 498, 497, 496, 495, 494, 493, 492])
        self.assertEqual(tool.selected_k_, 8)
        self.assertEqual((tool.calibration_size_, tool.calibration_rank_), (9, 9))
        query = self.X.iloc[[8, 2, 8]]
        result = tool.predict(query)
        self.assertEqual(result.index.tolist(), ["i", "c", "i"])
        np.testing.assert_array_equal(result.to_numpy(), [[492, 508]]*3)
        self.assertEqual(self.calls[0], [i/1000 for i in range(1, 1000)])
        self.assertEqual(self.calls[1], [.492, .508])
        tool = self.calibrate([450]*9)
        self.assertEqual(tool.selected_k_, 50)
        self.assertEqual(self.calibrate([550]*9).selected_k_, 50)
        self.assertEqual(self.calibrate([449.999]*9).selected_k_, 51)

    def test_ties_zero_width_and_duplicate_calibration_indices(self):
        X = self.X.set_axis(["duplicate"]*9)
        tool = NestedQuantileIntervals(self.quantiles).calibrate(
            X, pd.Series([500.]*9, index=X.index))
        self.assertEqual(tool.selected_k_, 0)
        np.testing.assert_array_equal(tool.predict(X).to_numpy(), [[500, 500]]*9)
        self.assertEqual(self.calls[-1], [.5])
        self.assertEqual(len(self.calls), 2)

    def test_step_quantiles_allow_nonstrict_monotonicity(self):
        def step(X, levels):
            return pd.DataFrame(np.tile(np.floor(np.asarray(levels)*10), (len(X), 1)),
                                index=X.index, columns=levels)
        tool = self.calibrate([4.]*9, step)
        self.assertEqual(tool.selected_k_, 1)
        np.testing.assert_array_equal(tool.predict(self.X).to_numpy(), [[4, 5]]*9)

    def test_exchangeable_holdout_rank_coverage_without_simulation(self):
        # Every possible held-out row is equally likely. Distinct grid scores
        # give exactly 9/10 coverage; the row with the largest score misses.
        labels = np.arange(500., 510.)
        covered = []
        for held_out in range(10):
            tool = self.calibrate(np.delete(labels, held_out))
            band = tool.predict(self.X.iloc[:1]).iloc[0]
            covered.append(band.lower <= labels[held_out] <= band.upper)
        self.assertEqual(covered, [True]*9+[False])

    def test_fractional_rank_selects_order_statistic_without_interpolation(self):
        X = pd.DataFrame({"x": range(100)})
        tool = NestedQuantileIntervals(self.quantiles).calibrate(
            X, pd.Series(np.arange(500., 600.)))
        self.assertEqual(tool.calibration_rank_, 91)
        self.assertEqual(tool.selected_k_, 90)

    def test_sentinel_and_insufficient_rank_reject_without_callback_or_clipping(self):
        for labels in ([.5]*9, [999.5]*9, [500]*8+[1000]):
            with self.assertRaisesRegex(ValueError, "sentinel 500"):
                self.calibrate(labels)
        calls_before = len(self.calls)
        for n in (0, 8):
            with self.assertRaisesRegex(ValueError, "Insufficient"):
                NestedQuantileIntervals(self.quantiles).calibrate(
                    self.X.iloc[:n], pd.Series([500.]*n, index=self.X.index[:n], dtype=float))
        self.assertEqual(len(self.calls), calls_before)

    def test_interior_crossing_rejected_even_when_selected_pair_would_be_ordered(self):
        def crossing(X, levels):
            result = self.quantiles(X, levels)
            result.iloc[:, 100] = 800
            return result
        with self.assertRaisesRegex(ValueError, "monotone"):
            self.calibrate([450]*9, crossing)

    def test_grid_and_alignment_contract(self):
        bad_callbacks = [
            lambda X, p: self.quantiles(X, p).iloc[::-1],
            lambda X, p: self.quantiles(X, p).iloc[:, ::-1],
            lambda X, p: self.quantiles(X, p).rename(columns={p[0]: str(p[0])}),
            lambda X, p: self.quantiles(X, p).iloc[:, :-1],
            lambda X, p: self.quantiles(X, p).set_axis([p[0]]*len(p), axis=1),
            lambda X, p: self.quantiles(X, p).astype(str),
            lambda X, p: self.quantiles(X, p)*np.nan,
            lambda X, p: self.quantiles(X, p)*np.inf,
        ]
        for callback in bad_callbacks:
            with self.subTest(callback=callback), self.assertRaises(ValueError):
                self.calibrate([450]*9, callback)
        with self.assertRaisesRegex(ValueError, "aligned"):
            NestedQuantileIntervals(self.quantiles).calibrate(
                self.X, pd.Series([450]*9, index=self.X.index[::-1]))

    def test_failed_recalibration_clears_previous_success(self):
        tool = self.calibrate([450]*9)
        for labels in ([1000]*9, [np.nan]*9):
            with self.assertRaises(ValueError):
                tool.calibrate(self.X, pd.Series(labels, index=self.X.index))
            self.assertIsNone(tool.selected_k_)
            self.assertIsNone(tool.calibration_rank_)
            self.assertIsNone(tool.calibration_size_)
            with self.assertRaisesRegex(ValueError, "calibrate"):
                tool.predict(self.X)
        tool = self.calibrate([450]*9)
        tool.quantiles_callback = lambda X, p: None
        with self.assertRaisesRegex(ValueError, "aligned"):
            tool.calibrate(self.X, pd.Series([450]*9, index=self.X.index))
        self.assertIsNone(tool.selected_k_)

    def test_invalid_configuration_and_uncalibrated_prediction(self):
        for coverage in (True, np.bool_(True), 0, 1, np.nan, np.inf, "0.9", [0.9]):
            with self.subTest(coverage=coverage), self.assertRaises(ValueError):
                NestedQuantileIntervals(self.quantiles, coverage=coverage)
        with self.assertRaises(ValueError):
            NestedQuantileIntervals(None)
        with self.assertRaisesRegex(ValueError, "calibrate"):
            NestedQuantileIntervals(self.quantiles).predict(self.X)

    def test_serving_pair_contract_and_full_grid_parity(self):
        tool = self.calibrate([450]*9)
        pair = tool.predict(self.X)
        full = self.quantiles(self.X, [i/1000 for i in range(1, 1000)])
        np.testing.assert_array_equal(pair.to_numpy(), full[[.45, .55]].to_numpy())
        tool.quantiles_callback = lambda X, p: pd.DataFrame(
            np.tile([2., 1.], (len(X), 1)), index=X.index, columns=p)
        with self.assertRaisesRegex(ValueError, "cross"):
            tool.predict(self.X)


if __name__ == "__main__":
    unittest.main()
