"""Pinned CatBoost call contract; no local training or optional model install."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from tfm_toolkit.tools.evaluation.label_error_detection import baselines


class FakeCatBoost:
    def __init__(self, **options):
        self.options = options

    def fit(self, X, y):
        self.training = X.copy()
        self.labels = y.copy()
        self.classes_ = np.array([1, 0])

    def predict_proba(self, X):
        self.query = X.copy()
        return np.column_stack((X.number.to_numpy() / 10, 1 - X.number.to_numpy() / 10))


class BaselineContracts(unittest.TestCase):
    def test_cpu_budget_and_training_only_schema_with_positional_query_order(self):
        X = pd.DataFrame({'number': [1, 2, 3, 4], 'category': ['a', 'b', 'a', 'b']}, index=[7] * 4)
        y = pd.Series([0, 1, 0, 1], index=X.index)
        query = pd.DataFrame({'category': ['new', None], 'number': [8, 6]}, index=[90, 90])
        before = query.copy(deep=True)
        with patch.object(baselines, 'version', return_value='1.2.8'), patch.dict('sys.modules', {'catboost': SimpleNamespace(CatBoostClassifier=FakeCatBoost)}):
            estimator = baselines.CatBoostProbabilityEstimator(seed=42, cpus=2).fit(X, y)
            result = estimator.predict_proba(query)
        self.assertTrue(result.index.equals(query.index))
        self.assertEqual(list(result.columns), [1, 0])
        np.testing.assert_allclose(result, [[.8, .2], [.6, .4]])
        self.assertEqual(estimator.model_.options['thread_count'], 2)
        self.assertEqual(estimator.model_.options['task_type'], 'CPU')
        self.assertFalse(estimator.model_.options['allow_writing_files'])
        self.assertEqual(set(estimator.model_.training.category), {'a', 'b'})
        self.assertEqual(estimator.model_.query.category.tolist(), ['new', '__tfm_missing__'])
        pd.testing.assert_frame_equal(query, before)

    def test_optional_version_and_resource_failures(self):
        for cpus in [0, True, 1.5]:
            with self.assertRaises(ValueError):
                baselines.CatBoostProbabilityEstimator(seed=42, cpus=cpus)
        with patch.object(baselines, 'version', return_value='1.2.10'):
            with self.assertRaisesRegex(RuntimeError, '1.2.8'):
                baselines.CatBoostProbabilityEstimator(seed=42, cpus=1).fit(pd.DataFrame({'a': [1, 2]}), pd.Series([0, 1]))


if __name__ == '__main__':
    unittest.main()
