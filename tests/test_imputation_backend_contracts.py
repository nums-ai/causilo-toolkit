"""Offline adapter contracts; these do not establish model-backed coverage."""
import sys
import types
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from tfm_toolkit import Predictor
from tfm_toolkit.backends import Causilo, KumoTabular, TabPFN


class Tensor:
    def __init__(self, values):
        self.values = np.asarray(values)
    def detach(self):
        return self
    def cpu(self):
        return self
    def numpy(self):
        return self.values


class AdapterTests(unittest.TestCase):
    def test_tabpfn_explicit_checkpoint_categories_and_index(self):
        calls = []
        class Estimator:
            inference_config_ = {'test_guard': 10}
            @classmethod
            def create_default_for_version(cls, version, **options):
                calls.append((version, options))
                return cls()
            def fit(self, X, y):
                self.value = y.iloc[0]
            def predict(self, X, **options):
                calls.append(options)
                return [self.value] * len(X)
        modules = {'tabpfn': types.SimpleNamespace(TabPFNClassifier=Estimator, TabPFNRegressor=Estimator),
                   'tabpfn.constants': types.SimpleNamespace(ModelVersion=types.SimpleNamespace(V3_5='v3.5'))}
        X = pd.DataFrame({'x': [1., 2.], 'kind': ['a', 'b'], 'flag': [True, False]})
        y = pd.Series([1., 3.])
        with patch.dict(sys.modules, modules):
            backend = TabPFN('regression', device='cuda')
            predictor = Predictor(backend=backend).fit(X, y)
            query = X.copy().set_axis([9, 9])
            output = predictor.predict(query)
        self.assertTrue(output.index.equals(query.index))
        self.assertEqual(calls[0][0], 'v3.5')
        self.assertEqual(calls[0][1]['categorical_features_indices'], [1, 2])
        self.assertEqual(calls[1], {'output_type': 'mean'})
        self.assertEqual(backend.inference_config_, {'test_guard': 10})

    def kumo_modules(self, task):
        calls = []
        class Table:
            @staticmethod
            def from_pandas(frame, **kwargs):
                calls.append((frame.copy(), kwargs))
                return frame
        class Generator:
            def __init__(self, **kwargs):
                pass
            def manual_seed(self, seed):
                return self
        class Model:
            def __init__(self, **kwargs):
                calls.append(kwargs)
            def fit(self, **kwargs):
                calls.append(kwargs)
            def predict(self, query):
                if task == 'classification':
                    return types.SimpleNamespace(numerical_columns=('__tfm_class_1', '__tfm_class_0'),
                                                 numerical=Tensor([[.9, .1], [.2, .8]]))
                return types.SimpleNamespace(numerical_columns=tuple(f'q{i:03d}' for i in range(1,1000)),
                                             numerical=Tensor(np.tile(np.arange(999), (len(query), 1))))
        return {'sdm': types.SimpleNamespace(TableTensor=Table, models=types.SimpleNamespace(KumoTabular=Model)),
                'torch': types.SimpleNamespace(Generator=Generator)}, calls

    def test_kumo_class_order_mapping_and_train_fitted_semantics(self):
        modules, calls = self.kumo_modules('classification')
        X = pd.DataFrame({'x': [1., 2.], 'kind': ['a', 'b']})
        y = pd.Series(['first', 'second'])
        query = X.copy().set_axis([7, 7])
        with patch.dict(sys.modules, modules):
            result = Predictor(backend=KumoTabular('classification')).fit(X, y).predict(query)
        self.assertEqual(result.tolist(), ['second', 'first'])
        self.assertTrue(result.index.equals(query.index))
        feature_calls = [
            c for c in calls if isinstance(c, tuple) and 'f0' in c[0].columns]
        self.assertEqual(feature_calls[0][1]['stypes'], {'f0': 'numerical', 'f1': 'categorical'})
        self.assertEqual(feature_calls[0][1]['stypes'], feature_calls[1][1]['stypes'])
        self.assertEqual(len([c for c in calls if isinstance(c, dict) and 'num_estimators' in c]), 1)

    def test_kumo_declared_quantile_mean(self):
        modules, _ = self.kumo_modules('regression')
        X = pd.DataFrame({'x': [1., 2.]})
        with patch.dict(sys.modules, modules):
            result = Predictor(backend=KumoTabular('regression')).fit(X, pd.Series([1., 2.])).predict(X)
        self.assertEqual(result.tolist(), [499., 499.])

    def test_kumo_named_probabilities_preserve_original_label_order(self):
        modules, _ = self.kumo_modules('classification')
        X = pd.DataFrame({'x': [1., 2.]}, index=[7, 7])
        y = pd.Series(['first', 'second'], index=X.index)
        with patch.dict(sys.modules, modules):
            prepared = KumoTabular('classification').prepare(X, y)
            probabilities = prepared.predict_proba(X)
        self.assertEqual(probabilities.columns.tolist(), ['second', 'first'])
        np.testing.assert_allclose(probabilities.to_numpy(), [[.9, .1], [.2, .8]])
        self.assertTrue(probabilities.index.equals(X.index))

    def test_fractional_numeric_categories_are_encoded_and_mapped_back(self):
        class Classifier:
            classes_ = np.array([0, 1])
            def __init__(self, **kwargs):
                pass
            def fit(self, X, y):
                np.testing.assert_array_equal(y, [0, 1, 0])
            def predict(self, X):
                return np.ones(len(X), dtype=int)
            def predict_proba(self, X):
                return np.tile([.2, .8], (len(X), 1))
        module = types.SimpleNamespace(CausiloClassifier=Classifier, CausiloRegressor=None)
        X = pd.DataFrame({'x': [1., 2., 3.]})
        y = pd.Series(pd.Categorical([.5, 1.5, .5]))
        with patch.dict(sys.modules, {'causilo': module}):
            prepared = Causilo('classification').prepare(X, y)
            self.assertEqual(prepared(X).tolist(), [1.5] * 3)
            self.assertEqual(prepared.predict_proba(X).columns.tolist(), [.5, 1.5])


if __name__ == '__main__':
    unittest.main()
