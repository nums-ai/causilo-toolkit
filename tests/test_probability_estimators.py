"""Mocked optional-provider contracts only; no model execution or downloads."""
from contextlib import nullcontext
import hashlib
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from tfm_toolkit.backends import probabilities as p


class FakeClassifier:
    def __init__(self, **options):
        self.options = options

    def fit(self, X, y):
        self.classes_ = np.array([1, 0])
        self.context = X.copy()
        return self

    def predict_proba(self, X):
        return np.array([[.8, .2], [.4, .6]])[:len(X)]


class FakeTable:
    def __init__(self, df):
        self.df = df

    def __getitem__(self, key):
        if isinstance(key, tuple):
            rows, column = key
            return FakeTable(self.df.iloc[rows][[column]])
        return FakeTable(self.df.iloc[key])

    def drop_columns(self, name):
        return FakeTable(self.df.drop(columns=name))


class FakeKumo:
    def __init__(self, **options):
        self.options = options

    def __call__(self, **arguments):
        self.arguments = arguments
        assert list(arguments['x_query'].df.columns) == ['a']
        assert len(arguments['y_context'].df) == 4
        assert not arguments['y_context'].df.isna().any().any()
        return SimpleNamespace(to_pandas=lambda: pd.DataFrame({'1': [.8, .4], '0': [.2, .6]}))


class ProbabilityContracts(unittest.TestCase):
    def setUp(self):
        self.X = pd.DataFrame({'a': [1., 2., 3., 4.]}, index=[20, 30, 30, 10])
        self.y = pd.Series([0, 1, 0, 1], index=self.X.index)
        self.query = pd.DataFrame({'a': [8., 7.]}, index=[91, 91])
        self.torch = SimpleNamespace(float32='float32', inference_mode=nullcontext,
                                     Generator=lambda **kw: SimpleNamespace(manual_seed=lambda seed: ('seed', seed)))

    def modules(self, name):
        mapping = {
            'causilo': SimpleNamespace(CausiloClassifier=FakeClassifier),
            'causilo.model_selection': SimpleNamespace(MODEL_SOURCES={('1.5', 'classification'): SimpleNamespace(
                repository='nums-ai/causilo-1.5', revision=p.CAUSILO_REVISION)}),
            'tabpfn': SimpleNamespace(TabPFNClassifier=FakeClassifier),
            'torch': self.torch,
        }
        return mapping[name]

    def assert_alignment(self, estimator):
        result = estimator.predict_proba(self.query)
        self.assertTrue(result.index.equals(self.query.index))
        self.assertEqual(list(result.columns), [0, 1])
        np.testing.assert_array_equal(result, [[.2, .8], [.6, .4]])
        self.assertEqual(list(estimator.classes_), [0, 1])
        with self.assertRaisesRegex(ValueError, 'columns'):
            estimator.predict_proba(self.query.rename(columns={'a': 'target'}))

    def test_constructors_are_inert_and_options_explicit(self):
        with patch.object(p, 'import_module', side_effect=AssertionError('provider imported')):
            for cls in [p.CausiloProbabilityEstimator, p.KumoProbabilityEstimator]:
                cls(device='cuda:0', seed=1, n_estimators=2)
            p.TabPFNProbabilityEstimator(device='cpu', seed=0, n_estimators=1, checkpoint_path='/missing')
        for options in [dict(device='auto', seed=0, n_estimators=1), dict(device='cpu', seed=True, n_estimators=1),
                        dict(device='cpu', seed=0, n_estimators=0)]:
            with self.assertRaises(ValueError):
                p.CausiloProbabilityEstimator(**options)

    def test_causilo_alignment_and_revision(self):
        with patch.object(p, 'version', return_value='1.5.1'), patch.object(p, 'import_module', side_effect=self.modules):
            estimator = p.CausiloProbabilityEstimator(device='cpu', seed=4, n_estimators=2).fit(self.X, self.y)
            self.assert_alignment(estimator)
            self.assertEqual(estimator._model.options['model_version'], '1.5')
            self.assertEqual(estimator._model.options['random_state'], 4)
        bad = self.modules('causilo.model_selection')
        bad.MODEL_SOURCES['1.5', 'classification'].revision = 'unexpected'
        with patch.object(p, 'version', return_value='1.5.1'), patch.object(p, 'import_module', side_effect=lambda name: bad if name.endswith('model_selection') else self.modules(name)):
            with self.assertRaisesRegex(RuntimeError, 'checkpoint source'):
                p.CausiloProbabilityEstimator(device='cpu', seed=0, n_estimators=1).fit(self.X, self.y)

    def test_version_and_context_fail_closed(self):
        estimator = p.CausiloProbabilityEstimator(device='cpu', seed=0, n_estimators=1)
        with patch.object(p, 'version', return_value='9.9.9'), patch.object(p, 'import_module', side_effect=AssertionError('import')):
            with self.assertRaisesRegex(RuntimeError, 'Require causilo'):
                estimator.fit(self.X, self.y)
        with self.assertRaises(ValueError):
            estimator.fit(self.X, self.y.reset_index(drop=True))
        with self.assertRaises(RuntimeError):
            estimator.predict_proba(self.query)

    def test_tabpfn_local_hash_and_normal_gate(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / p.TABPFN_FILENAME
            path.write_bytes(b'tiny mock checkpoint')
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            with patch.object(p, 'version', return_value='10.3.0'), patch.object(p, 'import_module', side_effect=self.modules):
                estimator = p.TabPFNProbabilityEstimator(device='cpu', seed=2, n_estimators=1, checkpoint_path=path)
                with self.assertRaisesRegex(RuntimeError, 'SHA256'):
                    estimator.fit(self.X, self.y)
                with patch.object(p, 'TABPFN_SHA256', digest):
                    estimator.fit(self.X, self.y)
                    self.assert_alignment(estimator)
                    self.assertFalse(estimator._model.options['ignore_pretraining_limits'])
                    # Authentication/license exceptions propagate, never get bypassed.
                    refusing = SimpleNamespace(TabPFNClassifier=lambda **kw: (_ for _ in ()).throw(PermissionError('license required')))
                    with patch.object(p, 'import_module', side_effect=lambda name: refusing if name == 'tabpfn' else self.modules(name)):
                        with self.assertRaisesRegex(PermissionError, 'license required'):
                            estimator.fit(self.X, self.y)
                        with self.assertRaises(RuntimeError):
                            estimator.predict_proba(self.query)

    def test_kumo_offline_reference_hash_and_alignment(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / 'models--nvidia--Kumo-Tabular'
            (root / 'refs').mkdir(parents=True)
            (root / 'refs/v1.0.1').write_text(p.KUMO_REVISION)
            snapshot = root / 'snapshots' / p.KUMO_REVISION
            (snapshot / 'small').mkdir(parents=True)
            weight = snapshot / 'small/classifier.pt'
            weight.write_bytes(b'tiny mock weight')
            (snapshot / 'config.json').write_text('{}')
            constants = SimpleNamespace(HF_HUB_OFFLINE=True, HF_HUB_CACHE=temp)
            sdm = SimpleNamespace(models=SimpleNamespace(KumoTabular=FakeKumo),
                                  infer_stypes=lambda df, overrides: overrides,
                                  TableTensor=SimpleNamespace(from_pandas=lambda **kw: FakeTable(kw['df'])))
            modules = lambda name: constants if name == 'huggingface_hub.constants' else sdm if name == 'sdm' else self.modules(name)
            estimator = p.KumoProbabilityEstimator(device='cpu', seed=5, n_estimators=2)
            with patch.object(p, 'version', return_value='0.3.0'), patch.object(p, 'import_module', side_effect=modules):
                with patch.dict('os.environ', {'HF_HUB_OFFLINE': '0'}):
                    with self.assertRaisesRegex(RuntimeError, 'HF_HUB_OFFLINE'):
                        estimator.fit(self.X, self.y)
                with patch.dict('os.environ', {'HF_HUB_OFFLINE': '1'}):
                    with self.assertRaisesRegex(RuntimeError, 'SHA256'):
                        estimator.fit(self.X, self.y)
                    with patch.object(p, 'KUMO_SHA256', hashlib.sha256(weight.read_bytes()).hexdigest()), patch.object(p, 'KUMO_CONFIG_SHA256', hashlib.sha256(b'{}').hexdigest()):
                        estimator.fit(self.X, self.y)
                        self.assert_alignment(estimator)
                        self.assertEqual(estimator._model.options['size'], 'small')
                        self.assertEqual(estimator._model.arguments['estimator_batch_size'], 1)
                        (root / 'refs/v1.0.1').write_text('wrong')
                        with self.assertRaisesRegex(RuntimeError, 'reference'):
                            estimator.fit(self.X, self.y)

    def test_probability_validation_and_float32_roundoff(self):
        with patch.object(p, 'version', return_value='1.5.1'), patch.object(p, 'import_module', side_effect=self.modules):
            estimator = p.CausiloProbabilityEstimator(device='cpu', seed=0, n_estimators=1).fit(self.X, self.y)
            for raw in [np.array([[np.nan, 1], [0, 1]]), np.ones((2, 2)), np.ones((3, 2))]:
                with patch.object(estimator._model, 'predict_proba', return_value=raw), self.assertRaises(ValueError):
                    estimator.predict_proba(self.query)
            rounded = np.array([[.2, .8000002], [.6, .4]], dtype=np.float32)
            with patch.object(estimator._model, 'predict_proba', return_value=rounded):
                actual = estimator.predict_proba(self.query)
                np.testing.assert_array_equal(actual.to_numpy(), rounded[:, ::-1])
            bad_order = pd.DataFrame([[.8, .2], [.4, .6]], index=[1, 0], columns=[1, 0])
            with patch.object(estimator._model, 'predict_proba', return_value=bad_order), self.assertRaises(ValueError):
                estimator.predict_proba(self.query)


if __name__ == '__main__':
    unittest.main()
