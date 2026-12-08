import importlib.util
import unittest
import warnings

import numpy as np
import pandas as pd

from tfm_toolkit.tools.context.per_query_context_selection.metrics import score_predictions


class MetricTests(unittest.TestCase):
    def test_regression_alignment_and_rmse(self):
        y = pd.Series([1., 3.], index=[4, 4])
        p = pd.Series([2., 2.], index=[4, 4])
        self.assertEqual(score_predictions(y, p, task="regression")["error"], 1.)
        with self.assertRaisesRegex(ValueError, "identity"):
            score_predictions(y, p.set_axis([0, 1]), task="regression")

    @unittest.skipUnless(importlib.util.find_spec("sklearn"), "Optional benchmark scikit-learn dependency")
    def test_binary_explicit_unsorted_class_order(self):
        y = pd.Series(["yes", "no", "yes", "no"])
        p = pd.DataFrame([[.9, .1], [.2, .8], [.7, .3], [.1, .9]], columns=["yes", "no"])
        score = score_predictions(y, p, task="binary", classes=["yes", "no"])
        self.assertEqual(score["error"], 0.)
        self.assertGreater(score["log_loss"], 0.)
        with self.assertRaisesRegex(ValueError, "class order"):
            score_predictions(y, p.iloc[:, ::-1], task="binary", classes=["yes", "no"])

    @unittest.skipUnless(importlib.util.find_spec("sklearn"), "Optional benchmark scikit-learn dependency")
    def test_multiclass_missing_test_class_and_log_loss(self):
        y = pd.Series(["a", "z"])
        p = pd.DataFrame([[.2, .7, .1], [.8, .1, .1]], columns=["z", "a", "m"])
        score = score_predictions(y, p, task="multiclass", classes=["z", "a", "m"])
        self.assertAlmostEqual(score["error"], -np.log(.7 * .8) / 2)

    def test_bad_probabilities_rejected_without_rescaling(self):
        y = pd.Series([0, 1])
        for values in ([[.7, .7], [.1, .9]], [[np.nan, .2], [.1, .9]], [[-.1, 1.1], [.1, .9]]):
            with self.assertRaisesRegex(ValueError, "Probability rows"):
                score_predictions(y, pd.DataFrame(values), task="binary", classes=[0, 1])

    @unittest.skipUnless(importlib.util.find_spec("sklearn"), "Optional benchmark scikit-learn dependency")
    def test_valid_float32_rows_are_canonicalized_explicitly(self):
        y = pd.Series([0, 1, 2])
        p = pd.DataFrame(np.tile(np.array([.2, .2, .6], dtype=np.float32), (3, 1)))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            score = score_predictions(y, p, task="multiclass", classes=[0, 1, 2])
        self.assertEqual(score["probability_normalization"], "float64_rows")
        self.assertFalse(any("sum to one" in str(w.message) for w in caught))


if __name__ == "__main__":
    unittest.main()
