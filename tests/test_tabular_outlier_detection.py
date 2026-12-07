"""Contract checks for label-free residual scoring through the public API."""
import unittest

import numpy as np
import pandas as pd

from tfm_toolkit.tools.decision.tabular_outlier_detection import ResidualOutlierDetector
from tfm_toolkit.tools.decision.tabular_outlier_detection.example import LeastSquares


class ResidualTests(unittest.TestCase):
    def setUp(self):
        self.train = pd.DataFrame({"a": np.arange(20.), "b": 2*np.arange(20.)})
        self.query = pd.DataFrame({"a": [21., 21.], "b": [42., -42.]}, index=[7, 7])

    def test_held_out_dependency_break_and_order(self):
        detector = ResidualOutlierDetector(LeastSquares).fit(self.train)
        result = detector.score_samples(self.query)
        self.assertTrue(result.index.equals(self.query.index))
        self.assertLess(result.iloc[0], 1e-10)
        self.assertGreater(result.iloc[1], 1)
        alone = detector.score_samples(self.query.iloc[:1])
        np.testing.assert_allclose(result.iloc[:1], alone)

    def test_reuse_matches_reprepare_and_counts(self):
        calls = []
        class Recording(LeastSquares):
            def prepare(inner, X, y):
                self.assertNotIn(y.name, X.columns)
                self.assertEqual(len(X), len(self.train))
                calls.append((X.copy(), y.copy()))
                return super().prepare(X, y)
        warm = ResidualOutlierDetector(Recording).fit(self.train)
        self.assertEqual(len(calls), 2)
        expected = warm.score_samples(self.query)
        warm.score_samples(self.query)
        self.assertEqual(len(calls), 2)
        cold = ResidualOutlierDetector(Recording, reuse=False).fit(self.train)
        np.testing.assert_allclose(cold.score_samples(self.query), expected)
        cold.score_samples(self.query)
        self.assertEqual(len(calls), 6)

    def test_no_labels_and_copies(self):
        detector = ResidualOutlierDetector(LeastSquares).fit(self.train)
        expected = detector.score_samples(self.query)
        self.train.iloc[:, :] = 999
        np.testing.assert_allclose(detector.score_samples(self.query), expected)
        with self.assertRaises(TypeError):
            detector.fit(self.train, pd.Series([0]*len(self.train)))

    def test_train_only_imputation_reordered_columns(self):
        detector = ResidualOutlierDetector(LeastSquares).fit(self.train)
        query = self.query.copy()
        query.iloc[0, 0] = np.nan
        expected = detector.score_samples(query.fillna(self.train.median()))
        np.testing.assert_allclose(detector.score_samples(query[["b", "a"]]), expected)

    def test_failures_and_failed_refit(self):
        detector = ResidualOutlierDetector(LeastSquares)
        with self.assertRaises(ValueError):
            detector.score_samples(self.query)
        for bad in (self.train.iloc[:0], self.train[["a"]], self.train.assign(a=np.inf),
                    self.train.assign(a=np.nan), self.train.assign(a="category")):
            with self.assertRaises(ValueError):
                detector.fit(bad)
        detector.fit(self.train)
        with self.assertRaises(ValueError):
            detector.score_samples(self.query.rename(columns={"a":"c"}))
        with self.assertRaises(ValueError):
            detector.fit(self.train.iloc[:0])
        with self.assertRaises(ValueError):
            detector.score_samples(self.query)

    def test_constants_empty_and_target_budget(self):
        detector = ResidualOutlierDetector(LeastSquares).fit(self.train.assign(c=3.))
        self.assertEqual(len(detector.score_samples(self.query.assign(c=3.).iloc[:0])), 0)
        self.assertGreater(detector.score_samples(self.query.assign(c=30.)).iloc[0], 1)
        a = ResidualOutlierDetector(LeastSquares, max_targets=1, seed=3).fit(self.train)
        b = ResidualOutlierDetector(LeastSquares, max_targets=1, seed=3).fit(self.train)
        self.assertEqual(a.targets_, b.targets_)
        self.assertEqual(len(a.targets_), 1)


if __name__ == '__main__':
    unittest.main()
