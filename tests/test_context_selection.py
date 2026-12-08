"""Public context policy contracts including peer independence and coverage."""

import unittest
import numpy as np
import pandas as pd

from tfm_toolkit import Predictor
from tfm_toolkit.tools.context.per_query_context_selection import FixedContext, MixedFeatureContext
from tfm_toolkit.tools.context.per_query_context_selection.example import ContextMean


class ContextSelectionTests(unittest.TestCase):
    def setUp(self):
        self.X = pd.DataFrame({"number": [0., 1., 10., np.nan],
                               "category": ["a", "a", "b", None]})
        self.y = pd.Series([0, 0, 1, 2])

    def test_mixed_known_geometry_and_missing(self):
        select = MixedFeatureContext(1).prepare(self.X, self.y)
        self.assertEqual(list(select(self.X.iloc[[2, 3]])), [(2,), (3,)])

    def test_peer_and_order_independence(self):
        select = MixedFeatureContext(2).prepare(self.X, self.y)
        together = list(select(self.X))
        self.assertEqual(together, [next(select(self.X.iloc[[i]])) for i in range(4)])
        self.assertEqual(together[::-1], list(select(self.X.iloc[::-1])))

    def test_class_coverage_and_impossible_cap(self):
        for cls in (FixedContext, MixedFeatureContext):
            rows = next(cls(3, classification=True).prepare(self.X, self.y)(self.X.iloc[:1]))
            self.assertEqual(set(self.y.iloc[list(rows)]), {0, 1, 2})
            with self.assertRaisesRegex(ValueError, "Class count"):
                list(cls(2, classification=True).prepare(self.X, self.y)(self.X.iloc[:1]))

    def test_all_rows_when_pool_fits(self):
        for cls in (FixedContext, MixedFeatureContext):
            self.assertEqual(next(cls(10).prepare(self.X, self.y)(self.X.iloc[:1])), (0, 1, 2, 3))

    def test_public_predictor_order(self):
        predictor = Predictor(backend=ContextMean(), context_policy=MixedFeatureContext(1))
        predictor.fit(self.X, self.y)
        self.assertEqual(predictor.predict(self.X.iloc[[2, 0, 3]]).tolist(), [1., 0., 2.])

    def test_ties_and_invalid_inputs(self):
        X = pd.DataFrame({"x": [1., 1., 1.]})
        y = pd.Series([0., 1., 2.])
        self.assertEqual(next(MixedFeatureContext(2).prepare(X, y)(X.iloc[:1])), (0, 1))
        for value in (0, True, 1.5):
            with self.assertRaises(ValueError):
                MixedFeatureContext(value)
        with self.assertRaises(ValueError):
            MixedFeatureContext(2, numeric_weight=-1)

    def test_embedding_cosine_and_query_eligibility(self):
        X = pd.DataFrame({"e0": [1., 0., -1.], "e1": [0., 1., 0.]})
        y = pd.Series([0, 1, 2])
        select = MixedFeatureContext(1, embedding_columns=("e0", "e1")).prepare(X, y)
        self.assertEqual(list(select(X)), [(0,), (1,), (2,)])
        select = MixedFeatureContext(2, embedding_columns=("e0", "e1"),
            eligibility=lambda query: np.array([False, True, False])).prepare(X, y)
        self.assertEqual(next(select(X.iloc[:1])), (1,))
        invalid = MixedFeatureContext(1, eligibility=lambda query: [0, 1, 2]).prepare(X, y)
        with self.assertRaisesRegex(ValueError, "boolean"):
            next(invalid(X.iloc[:1]))


if __name__ == "__main__":
    unittest.main()
