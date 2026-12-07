"""CPU contracts for strict held-out data preparation, comparators and scoring."""
import sys
import tempfile
import hashlib
import json
from pathlib import Path
import types
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from tfm_toolkit.backends.prepared import PreparedPrediction
from tfm_toolkit.tools.data.missing_value_imputation.comparators import (
    ExtensionsImputer, HyperImputeHeldout, MedianMode, TrainSchema, UnsupportedComparator)
from tfm_toolkit.tools.data.missing_value_imputation.downstream import evaluate_downstream
from tfm_toolkit.tools.data.missing_value_imputation.mixed_benchmark import reconstruction, seed_for, load_prepared_task, run_pair
from tfm_toolkit.tools.data.missing_value_imputation.mixed_data import load_official_task, sha256, index_sha256, categorical_inputs


class MixedAuditTests(unittest.TestCase):
    def test_train_only_encoding_restores_unseen_observed_categories_and_precision(self):
        train = pd.DataFrame({'x': [1.123456789, 3.123456789], 'category': ['b', 'a']})
        test = pd.DataFrame({'x': [np.nan, 99.], 'category': ['unseen', None]}, index=[9, 9])
        schema = TrainSchema().fit(train)
        encoded = schema.encode(test)
        self.assertTrue(np.isnan(encoded[0, 1]))
        self.assertEqual(schema.domains['category'], ('b', 'a'))
        output = MedianMode().fit(train).transform(test)
        self.assertEqual(output.iloc[0]['x'], train.x.median())
        self.assertEqual(output.iloc[0]['category'], 'unseen')
        self.assertEqual(output.iloc[1]['category'], 'b')
        self.assertTrue(output.index.equals(test.index))
        invalid = schema.encode(test)
        invalid[0, 0] = 2.
        invalid[1, 1] = .25
        with self.assertRaisesRegex(UnsupportedComparator, 'valid encoded'):
            schema.restore(invalid, test)

    def test_hyperimpute_is_explicitly_unsupported_for_frozen_reference(self):
        with self.assertRaisesRegex(UnsupportedComparator, 'refits|fit_transform'):
            HyperImputeHeldout().fit(pd.DataFrame({'x': [1., np.nan]}))

    def test_extensions_rejects_inconsistent_missing_target_routing(self):
        class Estimator:
            @classmethod
            def create_default_for_version(cls, *args, **kwargs):
                return cls()
        class Unsupervised:
            def __init__(self, **kwargs):
                pass
            def set_categorical_features(self, indices):
                self.categorical_features = indices
            def fit(self, data):
                self.data = data
            def use_classifier_(self, index, labels):
                return len(np.unique(labels)) <= 2
        modules = {'tabpfn': types.SimpleNamespace(TabPFNClassifier=Estimator, TabPFNRegressor=Estimator),
                   'tabpfn.constants': types.SimpleNamespace(ModelVersion=types.SimpleNamespace(V3_5='v3.5')),
                   'tabpfn_extensions.unsupervised': types.SimpleNamespace(TabPFNUnsupervisedModel=Unsupervised),
                   'torch': types.SimpleNamespace(tensor=lambda x, **k: np.asarray(x), float32=np.float32,
                                                  isnan=np.isnan)}
        train = pd.DataFrame({'cat': ['a', 'b', None], 'num': [1., 2., 3.]})
        with patch.dict(sys.modules, modules), self.assertRaisesRegex(UnsupportedComparator, 'routing disagrees'):
            ExtensionsImputer(device='cpu').fit(train)

    def test_official_split_order_and_target_separation(self):
        X = pd.DataFrame({'num': [10., 20., 30., 40.], 'cat': ['a', 'b', 'a', 'b'], 'flag':[True,False,True,False]}, index=[5, 6, 7, 8])
        y = pd.Series([0, 1, 0, 1], index=X.index, name='target')
        class Dataset:
            dataset_id, version = 123, 9
            md5_checksum = 'test-fixture'
            features = {i:types.SimpleNamespace(name=name,data_type=kind) for i,(name,kind) in enumerate([('num','numeric'),('cat','nominal'),('flag','nominal')])}
            data_file = None
            parquet_file = None
            def get_data(self, **kwargs):
                self.kwargs = kwargs
                return X.copy(), y.copy(), [False, True, False], ['num', 'cat', 'flag']
        class Task:
            target_name = 'target'
            def get_dataset(self):
                return Dataset()
            def get_train_test_split_indices(self, **kwargs):
                if kwargs != dict(repeat=0, fold=0, sample=0):
                    raise AssertionError('Wrong official split')
                return [2, 0], [3, 1]
        entry = dict(task_id=99, dataset_id=123, dataset_version='9', target_features=['target'],
                     categorical_predictors=['cat','flag'], official_metric='roc_auc', problem_type='binary',
                     license='CC0', data_md5='test-fixture')
        with tempfile.TemporaryDirectory() as scratch:
            source = Path(scratch) / 'data.arff'
            source.write_text('synthetic source fixture')
            Dataset.data_file = str(source)
            with patch.dict(sys.modules, {'openml': types.SimpleNamespace(tasks=types.SimpleNamespace(
                    get_task=lambda *a, **k: Task()))}):
                train, test, train_y, test_y, _, _, metadata = load_official_task(entry)
            self.assertEqual(metadata['source_file_sha256'], hashlib.sha256(source.read_bytes()).hexdigest())
        self.assertEqual(train.index.tolist(), [7, 5])
        self.assertEqual(test.index.tolist(), [8, 6])
        self.assertEqual(train_y.index.tolist(), train.index.tolist())
        self.assertEqual(test_y.index.tolist(), test.index.tolist())
        self.assertNotIn('target', train.columns)
        self.assertEqual(metadata['repeat'], 0)
        self.assertEqual(metadata['sdk_categorical_indicator_omissions'],['flag'])
        self.assertEqual(list(train['cat'].cat.categories),['a'])
        self.assertEqual(test['cat'].tolist(),['b','b'])
        self.assertEqual(list(train['flag'].cat.categories),[True])
        self.assertEqual(test['flag'].tolist(),[False,False])

    def test_official_binary_loss_receives_aligned_positive_probabilities(self):
        captured = []
        class Cleaner:
            ordered_class_labels = ['no', 'yes']
            ordered_class_labels_transformed = [0, 1]
            @classmethod
            def construct(cls, **kwargs):
                captured.append(kwargs['y'].copy())
                return cls()
            def transform(self, labels):
                return labels.map({'no': 0, 'yes': 1})
        class Scorer:
            def error(self, target, prediction):
                np.testing.assert_array_equal(target, [1, 0])
                np.testing.assert_allclose(prediction, [.9, .2])
                return .125
        class Backend:
            def prepare(self, X, y):
                np.testing.assert_array_equal(y, [1, 0])
                return PreparedPrediction(lambda q: pd.Series([1, 0], index=q.index),
                    probabilities=lambda q: pd.DataFrame([[.9, .1], [.2, .8]], columns=[1, 0], index=q.index))
        modules = {'autogluon.core.data.label_cleaner': types.SimpleNamespace(LabelCleaner=Cleaner),
                   'autogluon.core.metrics': types.SimpleNamespace(get_metric=lambda **k: Scorer())}
        X = pd.DataFrame({'feature': [1., 2.]}, index=[4, 4])
        y = pd.Series(['yes', 'no'], index=X.index)
        with patch.dict(sys.modules, modules):
            loss, predictions, metadata = evaluate_downstream(Backend(), X, y, X, y,
                                                              problem_type='binary', metric='roc_auc')
        self.assertEqual(loss, .125)
        self.assertEqual(predictions.columns.tolist(), [0, 1])
        self.assertEqual(metadata['positive_class'], 'yes')
        pd.testing.assert_series_equal(captured[0], y)

    def test_columnwise_macro_f1_and_mask_partition_seeds(self):
        truth = pd.DataFrame({'cat': ['a', 'a', 'b', 'b'], 'x': [0., 1., 2., 3.]})
        prediction = truth.copy()
        prediction['cat'] = ['a', 'a', 'a', 'b']
        mask = pd.DataFrame({'cat': [True] * 4, 'x': [False] * 4})
        metric = reconstruction(truth, prediction, mask, ['cat'])
        self.assertAlmostEqual(metric['categorical_macro_f1'], (.8 + 2 / 3) / 2)
        self.assertNotEqual(seed_for(1, 'mcar10', 'train'), seed_for(1, 'mcar10', 'test'))
        prediction.loc[0, 'x'] = 50.
        with self.assertRaisesRegex(ValueError, 'observed scalar'):
            reconstruction(truth, prediction, mask, ['cat'])

    def test_runner_path_records_hyperimpute_as_unsupported(self):
        X = pd.DataFrame({'a': np.arange(20.), 'cat': ['a', 'b'] * 10})
        y = pd.Series([0, 1] * 10)
        entry = dict(task_id=99, dataset_id=123, problem_type='binary',
                     official_metric='roc_auc', categorical_predictors=['cat'])
        metadata = dict(train_split_sha256='train', test_split_sha256='test')
        with tempfile.TemporaryDirectory() as scratch:
            records = run_pair(entry, metadata, X, X, y, y, pattern='mcar10',
                               methods=['hyperimpute'], backend='demo', device='cpu', repeats=1,
                               output=Path(scratch))
        self.assertEqual(records[0]['status'], 'unsupported')
        self.assertEqual(records[0]['error_type'], 'UnsupportedComparator')
        self.assertEqual(records[0]['downstream_status'], 'not_run')

    def test_preparation_binds_all_files_and_official_split_arrays(self):
        entry = dict(task_id=99, dataset_id=123, dataset_version='9', target_features=['label'],
                     categorical_predictors=['cat'], official_metric='roc_auc', problem_type='binary')
        X_train = pd.DataFrame({'cat': ['a', 'b'], 'x': [1., 2.]}, index=[2, 0])
        X_test = pd.DataFrame({'cat': ['b', 'a'], 'x': [3., 4.]}, index=[3, 1])
        frames = dict(X_train=X_train, X_test=X_test,
                      y_train=pd.DataFrame({'target': [0, 1]}, index=X_train.index),
                      y_test=pd.DataFrame({'target': [1, 0]}, index=X_test.index))
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            directory = root / '99'
            directory.mkdir()
            for name in frames:
                (directory / (name + '.parquet')).write_bytes(name.encode())
            train, test = np.array([2, 0], dtype=np.int64), np.array([3, 1], dtype=np.int64)
            np.savez(directory / 'split.npz', train=train, test=test)
            metadata = dict(task_id=99, dataset_id=123, dataset_version='9', target_name='label',
                native_categorical=['cat'], official_metric='roc_auc', problem_type='binary',
                repeat=0, fold=0, sample=0, source_rows=4, train_rows=2, test_rows=2,
                train_row_index_sha256=index_sha256(X_train.index), test_row_index_sha256=index_sha256(X_test.index),
                train_split_sha256=hashlib.sha256(train.tobytes()).hexdigest(),
                test_split_sha256=hashlib.sha256(test.tobytes()).hexdigest(),
                file_sha256={p.name: sha256(p) for p in directory.iterdir()})
            def write_manifest():
                (directory / 'metadata.json').write_text(json.dumps(metadata))
                (root / 'prepared.json').write_text(json.dumps(dict(source_manifest_sha256='frozen', records=[
                    dict(task_id=99, status='ok', metadata_sha256=sha256(directory / 'metadata.json'))])))
            write_manifest()
            with patch.object(pd, 'read_parquet', side_effect=lambda p: frames[p.stem].copy()):
                loaded = load_prepared_task(root, entry, 'frozen')
                pd.testing.assert_frame_equal(loaded[0], X_train)
                # Even re-bound file hashes cannot disguise a different split vector.
                np.savez(directory / 'split.npz', train=train[::-1], test=test)
                metadata['file_sha256']['split.npz'] = sha256(directory / 'split.npz')
                write_manifest()
                with self.assertRaisesRegex(ValueError, 'split arrays'):
                    load_prepared_task(root, entry, 'frozen')
                metadata['file_sha256'].pop('X_test.parquet')
                write_manifest()
                with self.assertRaisesRegex(ValueError, 'all five'):
                    load_prepared_task(root, entry, 'frozen')
                with self.assertRaisesRegex(ValueError, 'different frozen'):
                    load_prepared_task(root, entry, 'wrong')

    def test_resolved_file_identity_changes_when_artifact_changes(self):
        from tfm_toolkit.backends.provenance import file_identity, capture
        with tempfile.TemporaryDirectory() as scratch:
            path = Path(scratch) / 'weights.bin'
            path.write_bytes(b'first weights')
            first = file_identity(path)
            self.assertEqual(first['sha256'], hashlib.sha256(b'first weights').hexdigest())
            path.write_bytes(b'second different weights')
            self.assertNotEqual(first['sha256'], file_identity(path)['sha256'])
            with patch('importlib.metadata.version', return_value='wrong'):
                with self.assertRaisesRegex(ValueError, 'Benchmark pin'):
                    capture('model', 'model', 'expected', [path], {})


if __name__ == '__main__':
    unittest.main()


class TrainingCategorySchemaContracts(unittest.TestCase):
    def test_masked_only_and_query_only_categories_do_not_enter_training_vocabulary(self):
        train=pd.DataFrame({'cat':pd.Categorical(['visible',None],categories=['visible','masked_truth','query_only'])})
        test=pd.DataFrame({'cat':pd.Categorical(['query_only',None],categories=['visible','masked_truth','query_only'])})
        fitted,query=categorical_inputs(train,test,['cat'])
        self.assertEqual(list(fitted['cat'].cat.categories),['visible'])
        self.assertEqual(query.iloc[0,0],'query_only')
        self.assertTrue(pd.isna(query.iloc[1,0]))
        self.assertEqual(list(train['cat'].cat.categories),['visible','masked_truth','query_only'])

class MixedReportingContracts(unittest.TestCase):
    def test_all_categorical_reconstruction_has_no_numeric_metric(self):
        from tfm_toolkit.tools.data.missing_value_imputation.mixed_report import summarize
        source=Path(__file__).parents[1]/'src/tfm_toolkit/tools/data/missing_value_imputation/tabarena_manifest.json'
        task=next(e['task_id'] for e in json.loads(source.read_text())['tasks'] if e['eligible'])
        run=dict(backend='demo',source_manifest_sha256=sha256(source),pilot=True,versions={})
        row=dict(task_id=task,pattern='mcar10',method='toolkit',status='ok',
            reconstruction_status='ok',downstream_status='not_run',observed_preserved=True,
            all_supported_filled=True,mask_sha256='mask',train_split_sha256='train',test_split_sha256='test',
            reconstruction=dict(categorical_macro_f1=.7,numeric=None))
        report=summarize(run,[row])
        self.assertEqual(report['methods']['toolkit']['categorical_scorable_masks'],1)
        self.assertEqual(report['methods']['toolkit']['numeric_scorable_masks'],0)
        self.assertEqual(report['methods']['toolkit']['completed_reconstruction_masks'],1)
        self.assertFalse(report['mixed_gate_passed'])

    def test_full_sanity_coverage_never_replaces_named_comparators(self):
        from tfm_toolkit.tools.data.missing_value_imputation.mixed_report import summarize
        source=Path(__file__).parents[1]/'src/tfm_toolkit/tools/data/missing_value_imputation/tabarena_manifest.json'
        manifest=json.loads(source.read_text());rows=[]
        for entry in manifest['tasks']:
            if not entry['eligible']:
                continue
            for pattern in ['mcar10','mcar30','mar30']:
                for method in ['toolkit','median_mode','native']:
                    row=dict(task_id=entry['task_id'],pattern=pattern,method=method,backend='demo',status='ok',
                        reconstruction_status='not_applicable' if method=='native' else 'ok',downstream_status='ok',
                        mask_sha256='same',train_split_sha256='train',test_split_sha256='test',
                        observed_preserved=True,all_supported_filled=True,downstream_official_test_loss=1.,
                        reconstruction={'categorical_macro_f1':.99 if method=='toolkit' else .1,'numeric':{'scorable':False}})
                    rows.append(row)
        run=dict(backend='demo',source_manifest_sha256=sha256(source),pilot=False,versions={})
        result=summarize(run,rows,provenance_validated=True)
        self.assertTrue(result['full_toolkit_reconstruction'])
        self.assertTrue(result['full_native_pairing'])
        self.assertEqual(result['methods']['toolkit']['completed_reconstruction_masks'],102)
        self.assertIsNone(result['strongest_named_mixed_comparator'])
        self.assertIsNone(result['diagnostic_categorical_f1_delta_dataset_mean'])
        self.assertFalse(result['mixed_gate_passed'])
        with self.assertRaisesRegex(ValueError,'Duplicate'):
            summarize(run,rows+[rows[0]])
        rows[-1]['mask_sha256']='different'
        with self.assertRaisesRegex(ValueError,'different mask/split'):
            summarize(run,rows)

    def test_zero_native_loss_is_not_hidden_by_division(self):
        from tfm_toolkit.tools.data.missing_value_imputation.mixed_report import relative_loss
        self.assertEqual(relative_loss(0.,0.),0.)
        self.assertIsNone(relative_loss(.01,0.))
