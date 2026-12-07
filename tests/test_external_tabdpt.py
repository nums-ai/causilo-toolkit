"""Injected-SDK contracts only: no TabDPT installation, weights or model fits."""

import hashlib
from importlib.metadata import PackageNotFoundError
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from tfm_toolkit.tools.context.per_query_context_selection import external_tabdpt as external


class TabDPTTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / 'tabdpt1_3.safetensors'
        self.path.write_bytes(b'fake test checkpoint')
        self.digest = hashlib.sha256(self.path.read_bytes()).hexdigest()
        self.patch_hash = patch.object(external, 'EXPECTED_CHECKPOINT_SHA256', self.digest)
        self.patch_hash.start()
        self.addCleanup(self.patch_hash.stop)
        self.instances, self.fits, self.calls, self.seeds = [], [], [], []
        owner = self
        class FakeEstimator:
            max_features = 2
            max_num_classes = 2
            def __init__(self, **options):
                self.options = options
                self.compile = options['compile'] and options['device'] == 'cuda'
                self.use_flash = options['use_flash'] and options['device'] == 'cuda'
                owner.instances.append(self)
            def fit(self, X, y):
                self.classes = len(np.unique(y))
                owner.fits.append((X.copy(), y.copy()))
            def predict(self, X, **options):
                owner.calls.append(('predict', X.copy(), options))
                return np.sum(X, axis=1)
            def ensemble_predict_proba(self, X, **options):
                owner.calls.append(('proba', X.copy(), options))
                return np.tile(np.arange(1, self.classes+1) / np.arange(1, self.classes+1).sum(), (len(X), 1))
        self.sdk = types.SimpleNamespace(TabDPTClassifier=FakeEstimator, TabDPTRegressor=FakeEstimator)
        self.fake_modules = patch.dict(sys.modules, tabdpt=self.sdk, torch=types.SimpleNamespace(manual_seed=self.seeds.append))
        self.fake_modules.start()
        self.addCleanup(self.fake_modules.stop)
        self.fake_version = patch.object(external, 'version', return_value='1.3.2')
        self.fake_version.start()
        self.addCleanup(self.fake_version.stop)
        self.X = pd.DataFrame({'num': [1., np.nan, 5.], 'cat': ['z', None, 'a'], 'blank': [np.nan]*3}, index=[4, 4, 8])
        self.y = pd.Series(['B', 'A', 'B'], index=self.X.index)
        self.Q = pd.DataFrame({'num': [np.nan, 9.], 'cat': ['new', None], 'blank': [np.nan, np.nan]}, index=[9, 9])

    def provider(self, **options):
        return external.TabDPTReference(self.path, checkpoint_sha256=self.digest, **options)

    def test_constructor_fit_native_predict_arguments_and_variable_k(self):
        model = self.provider().fit(self.X, pd.Series([1., 2., 4.], index=self.X.index))
        constructor = self.instances[0].options
        self.assertEqual(constructor, dict(model_weight_path=str(self.path.resolve()), device='cuda',
            context_reduction='retrieval', faiss_metric='l2', normalizer='standard', missing_indicators=False,
            feature_reduction='pca', clip_sigma=8., use_flash=True, compile=False, verbose=False))
        self.assertEqual(self.seeds, [42])
        self.assertEqual(len(self.fits[0][0]), len(self.X))
        result = model.predict(self.Q, k=256)
        self.assertTrue(result.index.equals(self.Q.index))
        self.assertEqual(result.tolist(), [1., 8.])
        self.assertTrue(all(call[1].shape == (1, 3) for call in self.calls))
        self.assertEqual(self.calls[0][2], dict(context_size=256, batch_size=1, n_ensembles=8, seed=42, output_type='mean'))
        model.predict(self.Q[:1], k=512)
        self.assertEqual(self.calls[-1][2]['context_size'], 512)
        self.assertEqual(len(self.instances), 1)
        self.assertEqual(len(self.fits), 1)
        with self.assertRaisesRegex(ValueError, 'classification'):
            model.predict_proba(self.Q, k=1)

    def test_training_only_encoding_missing_unseen_and_column_reordering(self):
        model = self.provider().fit(self.X, self.y, task='binary')
        np.testing.assert_array_equal(self.fits[0][0], [[1, 0, 0], [3, -1, 0], [5, 1, 0]])
        np.testing.assert_array_equal(self.fits[0][1], [0, 1, 0])
        model.predict_proba(self.Q[['cat', 'blank', 'num']], k=2)
        np.testing.assert_array_equal(self.calls[0][1], [[3, -2, 0]])
        np.testing.assert_array_equal(self.calls[1][1], [[9, -1, 0]])
        self.Q.iloc[0, 1] = 'z'
        model.predict_proba(self.Q[:1], k=2)
        np.testing.assert_array_equal(self.calls[-1][1], [[3, 0, 0]])
        self.assertEqual(len(self.fits), 1)

    def test_probability_class_alignment_index_and_native_large_capacity_paths(self):
        labels = pd.Series(['C', 'A', 'B'], index=self.X.index)
        model = self.provider(device='cpu', compile=True, flash=True).fit(self.X, labels, task='multiclass')
        proba = model.predict_proba(self.Q, k=1)
        self.assertEqual(proba.columns.tolist(), ['C', 'A', 'B'])
        self.assertTrue(proba.index.equals(self.Q.index))
        np.testing.assert_allclose(proba.to_numpy(), [[1/6, 2/6, 3/6]]*2)
        self.assertEqual(model.predict(self.Q, k=1).tolist(), ['B', 'B'])
        metadata = model.fit_metadata_
        self.assertEqual(metadata['direct_feature_capacity'], 2)
        self.assertEqual(metadata['direct_class_capacity'], 2)
        self.assertEqual(metadata['feature_reduction'], 'pca')
        self.assertEqual(metadata['class_mode'], 'native_multidigit')
        self.assertFalse(metadata['flash_effective'])
        self.assertFalse(metadata['compile_effective'])
        self.assertFalse(metadata['capabilities']['source_id_ties'])
        self.assertFalse(metadata['capabilities']['class_coverage'])
        self.assertFalse(metadata['capabilities']['dynamic_eligibility'])

    def test_query_peers_and_order_are_separate_native_calls(self):
        model = self.provider().fit(self.X, self.y, task='binary')
        batch = model.predict_proba(self.Q, k=2)
        reverse = model.predict_proba(self.Q.iloc[::-1], k=2)
        pd.testing.assert_frame_equal(batch.iloc[::-1], reverse)
        self.assertTrue(all(len(X) == 1 for _, X, _ in self.calls))
        empty = model.predict_proba(self.Q.iloc[:0], k=2)
        self.assertEqual(empty.shape, (0, 2))
        self.assertEqual(model.predict(self.Q.iloc[:0], k=2).shape, (0,))

    def test_refit_creates_new_estimator_and_failed_refit_invalidates_state(self):
        model = self.provider().fit(self.X, self.y, task='binary')
        old = model._estimator
        new_labels = pd.Series(['E', 'D', 'E'], index=self.X.index)
        model.fit(self.X, new_labels, task='binary')
        self.assertIsNot(model._estimator, old)
        self.assertEqual(model.classes_.tolist(), ['E', 'D'])
        with self.assertRaises(ValueError):
            model.fit(self.X, self.y.reset_index(drop=True), task='binary')
        self.assertIsNone(model.fit_metadata_)
        with self.assertRaisesRegex(ValueError, 'Call fit'):
            model.predict(self.Q, k=1)

    def test_checkpoint_required_pinned_and_reverified_after_change(self):
        with self.assertRaisesRegex(ValueError, 'existing local'):
            external.TabDPTReference(self.path.parent/'missing', checkpoint_sha256=self.digest)
        with self.assertRaisesRegex(ValueError, 'pinned approved'):
            external.TabDPTReference(self.path, checkpoint_sha256='0'*64)
        model = self.provider().fit(self.X, self.y, task='binary')
        self.path.write_bytes(b'wrong bytes after fit')
        with self.assertRaisesRegex(ValueError, 'pinned SHA256'):
            model.fit(self.X, self.y, task='binary')
        self.assertEqual(len(self.instances), 1)
        with self.assertRaisesRegex(ValueError, 'Call fit'):
            model.predict(self.Q, k=1)

    def test_lazy_optional_version_and_no_silent_unsupported_options(self):
        self.fake_version.stop()
        with patch.object(external, 'version', side_effect=PackageNotFoundError('tabdpt')):
            provider = self.provider()  # Construction imports no optional SDK.
            with self.assertRaisesRegex(ImportError, 'tabdpt==1.3.2'):
                provider.fit(self.X, self.y, task='binary')
        with patch.object(external, 'version', return_value='1.2.0'):
            with self.assertRaisesRegex(RuntimeError, 'tabdpt==1.3.2'):
                self.provider().fit(self.X, self.y, task='binary')
        with self.assertRaises(TypeError):
            self.provider(eligibility=lambda q: None)
        with self.assertRaises(TypeError):
            self.provider(tie_by_index=True)
        self.assertEqual(self.instances, [])

    def test_bad_probabilities_regression_shape_schema_and_budgets_fail(self):
        model = self.provider().fit(self.X, self.y, task='binary')
        for row in [np.array([[.2, .2]]), np.array([[np.nan, .5]]), np.array([.4, .6]), np.array([[1.1, -.1]])]:
            with patch.object(model._estimator, 'ensemble_predict_proba', return_value=row), self.assertRaisesRegex(ValueError, 'invalid class probabilities'):
                model.predict_proba(self.Q, k=1)
        with self.assertRaisesRegex(ValueError, 'feature columns'):
            model.predict_proba(self.Q.drop(columns='cat'), k=1)
        bad = self.Q.copy()
        bad.iloc[0, 0] = np.inf
        with self.assertRaisesRegex(ValueError, 'finite or missing'):
            model.predict_proba(bad, k=1)
        for k in [0, True, 1.5]:
            with self.assertRaisesRegex(ValueError, 'positive integer'):
                model.predict(self.Q, k=k)
        reg = self.provider().fit(self.X, pd.Series([1., 2., 3.], index=self.X.index))
        with patch.object(reg._estimator, 'predict', return_value=np.array([[1.]])), self.assertRaisesRegex(ValueError, 'invalid regression'):
            reg.predict(self.Q, k=2)


if __name__ == '__main__':
    unittest.main()
