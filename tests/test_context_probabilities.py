import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from tfm_toolkit.backends import Causilo
from tfm_toolkit.tools.context.per_query_context_selection import MixedFeatureContext, ProbabilityPredictor


class FrequencyProvider:
    def __init__(self):
        self.contexts = []

    def prepare_proba(self, X, y):
        self.contexts.append(X.index.tolist())
        counts = y.value_counts(normalize=True).sort_index(ascending=False)
        def predict(queries):
            return pd.DataFrame(np.tile(counts.to_numpy(), (len(queries), 1)),
                                columns=counts.index, index=queries.index)
        return predict


class ProbabilityTests(unittest.TestCase):
    def setUp(self):
        self.X = pd.DataFrame({"x": [0., 1., 9., 10.]})
        self.y = pd.Series(["a", "a", "b", "b"])
        self.queries = pd.DataFrame({"x": [0., 10., 0.]}, index=[8, 2, 8])

    def test_existing_predictor_grouping_and_explicit_column_order(self):
        backend = FrequencyProvider()
        predictor = ProbabilityPredictor(backend=backend, classes=["b", "a", "c"],
                                         context_policy=MixedFeatureContext(1))
        predictor.fit(self.X, self.y)
        frame = predictor.predict_proba(self.queries)
        self.assertEqual(frame.columns.tolist(), ["b", "a", "c"])
        self.assertEqual(frame.index.tolist(), [8, 2, 8])
        self.assertEqual(frame.to_numpy().tolist(), [[0., 1., 0.], [1., 0., 0.], [0., 1., 0.]])
        self.assertEqual(len(backend.contexts), 2)
        self.assertEqual(predictor.predict(self.queries).tolist(), ["a", "b", "a"])

    def test_resident_global_context_and_empty_queries(self):
        backend = FrequencyProvider()
        predictor = ProbabilityPredictor(backend=backend, classes=["a", "b"]).fit(self.X, self.y)
        predictor.predict_proba(self.queries)
        predictor.predict_proba(self.queries)
        self.assertEqual(len(backend.contexts), 1)
        empty = predictor.predict_proba(self.queries.iloc[:0])
        self.assertEqual(empty.shape, (0, 2))

    def test_causilo_prepared_probability_contract_and_reuse_guard(self):
        class Classifier:
            def __init__(self):
                self.classes_ = np.array(["b", "a"])
            def fit(self, X, y):
                pass
            def predict_proba(self, X):
                return np.tile([.25, .75], (len(X), 1))
            def predict(self, X):
                return ["a"] * len(X)
        with patch.dict(sys.modules, {"causilo": SimpleNamespace(CausiloClassifier=Classifier, CausiloRegressor=None)}):
            backend = Causilo("classification", reuse_model=True)
            prepared = backend.prepare_proba(self.X, self.y)
            frame = prepared(self.queries)
            self.assertEqual(frame.columns.tolist(), ["b", "a"])
            self.assertEqual(frame.index.tolist(), [8, 2, 8])
            backend.prepare(self.X, self.y)
            with self.assertRaisesRegex(RuntimeError, "replaced"):
                prepared(self.queries)
        with self.assertRaisesRegex(ValueError, "classification"):
            Causilo("regression").prepare_proba(self.X, self.y)

    def test_malformed_provider_rejected(self):
        class BadProvider:
            def prepare_proba(self, X, y):
                return lambda q: pd.DataFrame([[.9, .9]] * len(q), columns=["a", "b"], index=q.index)
        predictor = ProbabilityPredictor(backend=BadProvider(), classes=["a", "b"]).fit(self.X, self.y)
        with self.assertRaisesRegex(ValueError, "invalid probability"):
            predictor.predict_proba(self.queries)


if __name__ == "__main__":
    unittest.main()
