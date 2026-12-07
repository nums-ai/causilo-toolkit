import unittest

import numpy as np
import pandas as pd

from tfm_toolkit.tools.evaluation.label_error_detection.downstream import evaluate_corrections


class PriorClassifier:
    labels_seen = []

    def fit(self, X, y):
        self.labels_seen.append(y.to_numpy().copy())
        self.classes_ = [1, 0]  # Exercise explicit column alignment.
        self.p = y.mean()

    def predict_proba(self, X):
        return np.tile([self.p, 1 - self.p], (len(X), 1))


class CorrectionTests(unittest.TestCase):
    def setUp(self):
        PriorClassifier.labels_seen = []
        self.X = pd.DataFrame({'feature': np.arange(100)}, index=[7] * 100)
        self.original = pd.Series([0] * 50 + [1] * 50, index=self.X.index)
        self.observed = self.original.copy()
        self.observed.iloc[[0, 30]] = 1
        self.test = pd.DataFrame({'feature': [101, 102]})
        self.ytest = pd.Series([0, 1])
        self.kw = dict(estimator_factory=PriorClassifier, classes=[0, 1])

    def test_only_reviewed_truth_is_corrected_and_test_is_unchanged(self):
        before = self.ytest.copy()
        result = evaluate_corrections(self.X, self.observed, self.original, self.test, self.ytest,
                                      rankings={'candidate': np.arange(100)}, **self.kw)
        self.assertEqual(result['candidate']['review_budget'], 20)
        self.assertEqual(result['candidate']['corrected_planted_labels'], 1)
        self.assertEqual(PriorClassifier.labels_seen[2][0], 0)
        self.assertEqual(PriorClassifier.labels_seen[2][30], 1)
        self.assertEqual(self.observed.iloc[0], 1)
        pd.testing.assert_series_equal(before, self.ytest)
        self.assertAlmostEqual(result['reference_original']['downstream_log_loss'], np.log(2))

    def test_reject_incomplete_or_duplicate_review_queue(self):
        for order in [np.arange(20), np.zeros(100, dtype=int)]:
            with self.assertRaisesRegex(ValueError, 'complete permutation'):
                evaluate_corrections(self.X, self.observed, self.original, self.test, self.ytest,
                                     rankings={'candidate': order}, **self.kw)


if __name__ == '__main__':
    unittest.main()
