"""Opt-in model reuse must not silently reuse another fitted context."""
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
from tfm_toolkit.backends import Causilo


class ReuseTests(unittest.TestCase):
    def test_reuse_and_explicit_stale_context_failure(self):
        created = []
        class Estimator:
            def __init__(self):
                created.append(self)
            def fit(self, X, y):
                self.mean = y.mean()
            def predict(self, X):
                return [self.mean] * len(X)
        X, y = pd.DataFrame({"x": [1., 2.]}), pd.Series([0., 2.])
        with patch.dict(sys.modules, {"causilo": SimpleNamespace(CausiloRegressor=Estimator, CausiloClassifier=None)}):
            backend = Causilo("regression", reuse_model=True)
            first = backend.prepare(X, y)
            self.assertEqual(first(X).tolist(), [1., 1.])
            second = backend.prepare(X, y + 10)
            self.assertEqual(second(X).tolist(), [11., 11.])
            with self.assertRaisesRegex(RuntimeError, "replaced"):
                first(X)
            self.assertEqual(len(created), 1)
            independent = Causilo("regression")
            old = independent.prepare(X, y)
            independent.prepare(X, y + 10)
            self.assertEqual(old(X).tolist(), [1., 1.])


if __name__ == "__main__":
    unittest.main()
