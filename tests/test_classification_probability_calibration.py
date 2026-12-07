"""Class identity and leakage contracts precede calibration quality experiments."""
import unittest

import numpy as np
import pandas as pd

from tfm_toolkit.tools.decision.classification_probability_calibration import ProbabilityCalibrator


class CalibrationContracts(unittest.TestCase):
    def setUp(self):
        self.p = pd.DataFrame([[.8, .2], [.2, .8]] * 16,
                              columns=["zebra", "ant"], index=range(100, 132))
        self.y = pd.Series(["zebra", "ant"] * 16, index=self.p.index)

    def fit(self, method="temperature", p=None, y=None):
        return ProbabilityCalibrator(method=method).fit(
            self.p if p is None else p, self.y if y is None else y,
            model_fit_ids=range(50))

    def test_class_order_reordered_at_prediction_and_row_order_preserved(self):
        model = self.fit()
        q = self.p.iloc[:4].copy()
        q.index = [200, 200, 201, 199]
        expected = model.transform(q)
        actual = model.transform(q[["ant", "zebra"]])
        pd.testing.assert_frame_equal(actual, expected)
        self.assertEqual(list(actual.columns), ["zebra", "ant"])
        np.testing.assert_allclose(actual.sum(axis=1), 1)

    def test_overlapping_fit_rows_rejected(self):
        with self.assertRaisesRegex(ValueError, "disjoint"):
            ProbabilityCalibrator().fit(self.p, self.y, model_fit_ids=[100])

    def test_shuffled_labels_rejected(self):
        with self.assertRaisesRegex(ValueError, "index"):
            self.fit(y=self.y.iloc[::-1])

    def test_missing_calibration_class_falls_back_without_dropping_column(self):
        model = self.fit(y=pd.Series("zebra", index=self.p.index))
        self.assertEqual(model.fallback_reason_, "insufficient_class_support")
        pd.testing.assert_frame_equal(model.transform(self.p), self.p)

    def test_invalid_probabilities_and_class_labels_rejected(self):
        for values in ([[np.nan, 1.]], [[-.1, 1.1]], [[.3, .3]]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                self.fit(p=pd.DataFrame(values, columns=self.p.columns),
                         y=pd.Series(["zebra"]))
        with self.assertRaisesRegex(ValueError, "class"):
            self.fit(y=pd.Series("unknown", index=self.p.index))

    def test_unknown_prediction_class_rejected(self):
        with self.assertRaisesRegex(ValueError, "class"):
            self.fit().transform(self.p.rename(columns={"ant": "bee"}))

    def test_fitted_state_required(self):
        with self.assertRaisesRegex(ValueError, "fit"):
            ProbabilityCalibrator().transform(self.p)


if __name__ == "__main__":
    unittest.main()
