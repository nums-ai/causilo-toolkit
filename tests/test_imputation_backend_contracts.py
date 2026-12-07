"""Offline adapter contracts; these do not establish model-backed coverage."""
import sys
import types
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from tfm_toolkit import Predictor
from tfm_toolkit.backends import BackendSession, Causilo, KumoTabular, TabPFN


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

    def test_kumo_amp_covers_fit_prediction_and_context_restoration(self):
        from contextlib import contextmanager
        from tfm_toolkit.tools.data.missing_value_imputation.runtime import PredictorFactory
        modules,calls=self.kumo_modules('regression')
        active={'depth':0}; checks=[]
        @contextmanager
        def autocast(device_type,*,dtype):
            self.assertEqual((device_type,dtype),('cuda','fp16'))
            active['depth']+=1
            try:
                yield
            finally:
                active['depth']-=1
        base=modules['sdm'].models.KumoTabular
        class Model(base):
            def fit(self,**kwargs):
                checks.append(active['depth']>0)
                self.value=kwargs['y']['target'].iloc[0]
            def predict(self,query):
                checks.append(active['depth']>0)
                return types.SimpleNamespace(numerical_columns=tuple(f'q{i:03d}' for i in range(1,1000)),
                    numerical=Tensor(np.full((len(query),999),self.value)))
        modules['sdm'].models.KumoTabular=Model
        modules['torch'].amp=types.SimpleNamespace(autocast=autocast)
        modules['torch'].float16='fp16'
        X=pd.DataFrame({'x':[1.,2.]})
        with patch.dict(sys.modules,modules):
            factory=PredictorFactory('kumo',device='cuda',kumo_precision='amp_fp16')
            first=factory('regression').fit(X,pd.Series([1.,2.]))
            second=factory('regression').fit(X,pd.Series([8.,10.]))
            self.assertEqual(second.predict(X).tolist(),[8.,8.])
            self.assertEqual(first.predict(X).tolist(),[1.,1.])
            self.assertTrue(checks and all(checks))
            self.assertEqual(factory.statistics()['model_instances'],1)
        with self.assertRaisesRegex(ValueError,'on CUDA'):
            KumoTabular('regression',device='cpu',precision='amp_fp16')

    def test_kumo_declared_quantile_mean(self):
        modules, _ = self.kumo_modules('regression')
        X = pd.DataFrame({'x': [1., 2.]})
        with patch.dict(sys.modules, modules):
            result = Predictor(backend=KumoTabular('regression')).fit(X, pd.Series([1., 2.])).predict(X)
        self.assertEqual(result.tolist(), [499., 499.])

    def test_kumo_compiled_callable_is_resident_and_restores_each_context(self):
        from tfm_toolkit.tools.data.missing_value_imputation.runtime import PredictorFactory
        modules,_=self.kumo_modules('regression')
        base=modules['sdm'].models.KumoTabular
        compiled=[]
        class Model(base):
            def fit(self,**kwargs):
                self.value=kwargs['y']['target'].iloc[0]
            def predict(self,query):
                return types.SimpleNamespace(numerical_columns=tuple(f'q{i:03d}' for i in range(1,1000)),
                    numerical=Tensor(np.full((len(query),999),self.value)))
            def _compile_predict(self,**kwargs):
                compiled.append(kwargs)
                return self.predict
        modules['sdm'].models.KumoTabular=Model
        modules['torch'].__version__='2.15.0+cu132'
        X=pd.DataFrame({'x':[1.,2.]})
        with patch.dict(sys.modules,modules), patch('importlib.metadata.version',return_value='0.3.0'):
            factory=PredictorFactory('kumo',device='cuda',kumo_compile=True)
            first=factory('regression').fit(X,pd.Series([1.,2.]))
            second=factory('regression').fit(X,pd.Series([8.,10.]))
            self.assertEqual(second.predict(X).tolist(),[8.,8.])
            self.assertEqual(first.predict(X).tolist(),[1.,1.])
            self.assertEqual(first.predict(X).tolist(),[1.,1.])
            self.assertEqual(compiled,[dict(fullgraph=True,dynamic=False)])
            self.assertEqual(factory.statistics()['model_instances'],1)
        with self.assertRaisesRegex(ValueError,'requires CUDA'):
            KumoTabular('regression',device='cpu',compile_predict=True)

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

    def test_shared_session_restores_old_contexts_after_switches_and_input_mutation(self):
        from concurrent.futures import ThreadPoolExecutor
        import time
        constructed = []
        class Regressor:
            def __init__(self, **kwargs):
                constructed.append(self)
            def fit(self, X, y):
                self.value = float(y.mean())
            def predict(self, X):
                time.sleep(.001)
                return [self.value] * len(X)
        session = BackendSession()
        X = pd.DataFrame({'x': [1., 2.]})
        first_y, second_y = pd.Series([0., 2.]), pd.Series([8., 10.])
        module = types.SimpleNamespace(CausiloRegressor=Regressor, CausiloClassifier=None)
        with patch.dict(sys.modules, {'causilo': module}):
            first = Causilo('regression', session=session).prepare(X, first_y)
            second = Causilo('regression', session=session).prepare(X, second_y)
            first_y.iloc[:] = 999.
            second_y.iloc[:] = -999.
            with ThreadPoolExecutor(max_workers=2) as executor:
                calls = [first, second] * 10
                results = list(executor.map(lambda prepared: prepared(X).tolist(), calls))
            for i, result in enumerate(results):
                self.assertEqual(result, [1., 1.] if i % 2 == 0 else [9., 9.])
            self.assertEqual(len(constructed), 1)
            self.assertEqual(session.statistics()['model_instances'], 1)
            with self.assertRaisesRegex(ValueError, 'fixed options'):
                Causilo('regression', device='different', session=session).prepare(X, pd.Series([1., 2.]))
            self.assertEqual(first(X).tolist(), [1., 1.])

    def test_tabpfn_session_updates_each_context_categorical_positions(self):
        class Estimator:
            model_path = 'checkpoint.safetensors'
            @classmethod
            def create_default_for_version(cls, version, **options):
                return cls()
            def set_params(self, **options):
                for key, value in options.items():
                    setattr(self, key, value)
                if 'categorical_features_indices' in options:
                    self.categories = options['categorical_features_indices']
                return self
            def fit(self, X, y):
                expected = [i for i, d in enumerate(X.dtypes) if not pd.api.types.is_numeric_dtype(d)]
                if self.categories != expected:
                    raise AssertionError('Wrong context categorical positions')
                self.value = y.mean()
                self.models_ = [spec.model for spec in self.model_path] if isinstance(self.model_path, list) else [object()]
                self.configs_ = [{}]
                self.inference_config_ = {'native_guard': 10}
            def predict(self, X, **kwargs):
                return [self.value] * len(X)
        modules = {'tabpfn': types.SimpleNamespace(TabPFNClassifier=Estimator, TabPFNRegressor=Estimator),
                   'tabpfn.constants': types.SimpleNamespace(ModelVersion=types.SimpleNamespace(V3_5='v3.5')),
                   'tabpfn.base': types.SimpleNamespace(ModelSpecs=lambda **kwargs: types.SimpleNamespace(**kwargs))}
        session = BackendSession()
        first_X = pd.DataFrame({'cat': ['a', 'b'], 'x': [1., 2.]})
        second_X = pd.DataFrame({'x': [1., 2.]})
        positions = [0]
        with patch.dict(sys.modules, modules):
            first = TabPFN('regression', session=session, categorical_features_indices=positions).prepare(first_X, pd.Series([0., 2.]))
            positions[:] = [99]
            # A different derived schema may share weights, while each closure
            # retains a copy of its own categorical positions.
            second = TabPFN('regression', session=BackendSession()).prepare(second_X, pd.Series([8., 10.]))
            self.assertEqual(first(first_X).tolist(), [1., 1.])
            self.assertEqual(second(second_X).tolist(), [9., 9.])
            auto_session = BackendSession()
            auto_first = TabPFN('regression', session=auto_session).prepare(first_X, pd.Series([0., 2.]))
            auto_second = TabPFN('regression', session=auto_session).prepare(second_X, pd.Series([8., 10.]))
            self.assertEqual(auto_first(first_X).tolist(), [1., 1.])
            self.assertEqual(auto_second(second_X).tolist(), [9., 9.])
            self.assertEqual(auto_session.statistics()['model_instances'], 1)

    def test_sessions_require_reproducible_integer_seeds(self):
        class Estimator:
            def __init__(self, **kwargs):
                raise AssertionError('Seed guard must run before model construction')
        module = types.SimpleNamespace(CausiloRegressor=Estimator, CausiloClassifier=None)
        X = pd.DataFrame({'x': [1., 2.]})
        with patch.dict(sys.modules, {'causilo': module}):
            for seed in [None, True, np.random.default_rng(1)]:
                with self.assertRaisesRegex(ValueError, 'integer random_state'):
                    Causilo('regression', random_state=seed, session=BackendSession()).prepare(X, pd.Series([1., 2.]))
        with self.assertRaisesRegex(ValueError, 'integer'):
            KumoTabular('regression', random_state=None, session=BackendSession())


if __name__ == '__main__':
    unittest.main()

class ProvenanceSessionContracts(unittest.TestCase):
    def test_fixed_profile_capture_is_cached_copied_and_revalidated(self):
        from tfm_toolkit.backends.session import BackendSession
        session=BackendSession()
        key=('test','regression')
        calls=[]
        current={'source':'a','weights':['one']}
        def resolve():
            calls.append(1)
            return current
        with self.assertRaisesRegex(ValueError,'Prepare'):
            session.record_provenance(key,resolve)
        session.prepare(key,{},object,lambda model:None)
        first=session.record_provenance(key,resolve)
        first['weights'].append('mutated')
        second=session.record_provenance(key,resolve)
        self.assertEqual(second,current)
        self.assertEqual(len(calls),1)
        self.assertEqual(session.validate_provenance()['revalidated_profiles'],1)
        current['source']='changed'
        with self.assertRaisesRegex(ValueError,'changed during'):
            session.validate_provenance()
