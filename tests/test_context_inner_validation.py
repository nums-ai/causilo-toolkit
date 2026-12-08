import unittest
import numpy as np
import pandas as pd

from tfm_toolkit import Predictor
from tfm_toolkit.tools.context.per_query_context_selection.example import ContextMean
from tfm_toolkit.tools.context.per_query_context_selection.inner_validation import choose_baseline, validate_folds


class InnerValidationTests(unittest.TestCase):
    def test_boundary_violations_rejected(self):
        folds = [([0, 1], [2, 3])]
        with self.assertRaisesRegex(ValueError, "group boundaries"):
            validate_folds(4, folds, regime="grouped", groups=[1, 2, 1, 3])
        with self.assertRaisesRegex(ValueError, "follow training"):
            validate_folds(4, folds, regime="temporal", times=[1, 3, 2, 4])
        with self.assertRaisesRegex(ValueError, "overlap"):
            validate_folds(4, [([0, 1], [1, 2])])
        with self.assertRaisesRegex(ValueError, "training-side"):
            validate_folds(4, [([0, 4], [2, 3])])

    def test_fresh_inner_fits_and_deterministic_selection(self):
        X, y = pd.DataFrame({"x": range(6)}), pd.Series([0., 0., 1., 1., 2., 2.])
        factories = {"b": lambda: Predictor(backend=ContextMean()),
                     "a": lambda: Predictor(backend=ContextMean())}
        result = choose_baseline(X, y, candidates=factories, folds=[([0, 1], [2, 3]), ([0, 1, 2, 3], [4, 5])],
            score=lambda expected, predicted: np.sqrt(np.mean((expected - predicted) ** 2)),
            regime="temporal", times=range(6))
        self.assertEqual(result["selected"], "a")
        self.assertEqual(result["candidates"]["a"]["fold_errors"], [1., 1.5])
        shared = Predictor(backend=ContextMean())
        with self.assertRaisesRegex(ValueError, "fresh"):
            choose_baseline(X, y, candidates={"a": lambda: shared},
                folds=[([0, 1], [2, 3]), ([0, 1, 2, 3], [4, 5])], score=lambda y, p: 1.)


if __name__ == "__main__":
    unittest.main()
