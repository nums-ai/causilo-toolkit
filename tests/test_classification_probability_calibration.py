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

    def test_non_iid_selection_requires_declared_folds(self):
        model = ProbabilityCalibrator().fit(self.p, self.y, model_fit_ids=range(50),
                                            regime="temporal")
        self.assertEqual(model.fallback_reason_, "selection_folds_unavailable")
        pd.testing.assert_frame_equal(model.transform(self.p), self.p)

    def test_external_fold_overlap_rejected(self):
        with self.assertRaisesRegex(ValueError, "disjoint"):
            ProbabilityCalibrator().fit(self.p, self.y, model_fit_ids=range(50),
                regime="grouped", cv_splits=[(list(range(16)), list(range(8, 24)))])

    def test_methods_preserve_multiclass_shape(self):
        rng = np.random.default_rng(19)
        values = rng.dirichlet(np.ones(3), 60)
        p = pd.DataFrame(values, columns=["z", "a", "q"], index=range(100, 160))
        y = pd.Series(["z", "a", "q"] * 20, index=p.index)
        for method in ("sigmoid", "isotonic", "temperature", "dirichlet",
                       "conventional_policy", "blend"):
            with self.subTest(method=method):
                out = self.fit(method, p, y).transform(p)
                self.assertEqual(out.shape, p.shape)
                self.assertEqual(list(out.columns), list(p.columns))
                self.assertTrue(np.isfinite(out).all().all())
                np.testing.assert_allclose(out.sum(axis=1), 1)

    def test_label_codes_are_not_silently_sorted(self):
        p = self.p.set_axis([7, 2], axis=1)
        y = self.y.map({"zebra": 7, "ant": 2})
        out = self.fit("sigmoid", p, y).transform(p)
        self.assertGreater(out.iloc[0, 0], out.iloc[0, 1])

    def test_duplicate_calibration_ids_rejected(self):
        p = self.p.set_axis([100]*len(self.p))
        with self.assertRaisesRegex(ValueError, "unique"):
            self.fit(p=p, y=self.y.set_axis(p.index))

    def test_boundary_probabilities_do_not_break_binary_beta(self):
        p = self.p.copy()
        p.iloc[0] = [1., 0.]
        p.iloc[1] = [0., 1.]
        out = self.fit("beta", p, self.y).transform(p)
        self.assertTrue(np.isfinite(out).all().all())
        np.testing.assert_allclose(out.sum(axis=1), 1)

    def test_failed_refit_preserves_verified_old_state(self):
        fitted = self.fit()
        before = fitted.transform(self.p)
        with self.assertRaisesRegex(ValueError, "disjoint"):
            fitted.fit(self.p, self.y, model_fit_ids=self.p.index)
        pd.testing.assert_frame_equal(before, fitted.transform(self.p))

    def test_native_float32_probability_rows_are_canonicalized_for_raw(self):
        p = pd.DataFrame(np.array([[.2,.2,.6]], dtype=np.float32), columns=["a","b","c"], index=[100])
        y = pd.Series(["c"], index=p.index)
        model = ProbabilityCalibrator(method="raw").fit(p, y, model_fit_ids=[1,2])
        out = model.transform(p)
        np.testing.assert_allclose(out.sum(axis=1), 1, rtol=0, atol=1e-15)
        np.testing.assert_allclose(out.to_numpy(), p.to_numpy(), rtol=0, atol=3e-8)


if __name__ == "__main__":
    unittest.main()
