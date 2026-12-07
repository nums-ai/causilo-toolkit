"""Tiny orchestration contracts; fake probabilities never count as benchmark data."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from tfm_toolkit.tools.evaluation.label_error_detection.datasets import load_aqua_dataset
from tfm_toolkit.tools.evaluation.label_error_detection.run_cell import execute_cell, validate_noise
from tfm_toolkit.tools.evaluation.label_error_detection.noise import AQUA_REVISION
from tfm_toolkit.tools.evaluation.label_error_detection._artifact_contracts import protocol, seal_noise_artifact


class CountingPrior:
    fits = 0

    def fit(self, X, y):
        type(self).fits += 1
        self.classes_ = np.array([1, 0])
        self.p = y.mean()
        self.provenance_ = {'scope': 'fake prior contract only'}
        return self

    def predict_proba(self, X):
        return np.tile([self.p, 1 - self.p], (len(X), 1))


@unittest.skipUnless(importlib.util.find_spec('cleanlab') and importlib.util.find_spec('sklearn'),
                     'optional benchmark dependencies')
class CellContracts(unittest.TestCase):
    def fixture(self, directory):
        path = Path(directory) / 'car.data'
        rows = [[i, i % 3, i % 4, i % 5, i % 6, i % 7, 'unacc' if i % 2 else 'acc'] for i in range(200)]
        pd.DataFrame(rows).to_csv(path, index=False, header=False)
        data = load_aqua_dataset('car_evaluation', directory)
        noisy = data.y_train.to_numpy().copy()
        noisy[:8] = 1 - noisy[:8]
        artifact = dict(row_ids=list(data.train_ids), observed_labels=noisy.tolist(), data_manifest=data.manifest,
                        noise_manifest=dict(aqua_revision=AQUA_REVISION, nominal_rate=.05, seed=42,
                                            mechanism='uniform', source_sha256=protocol()['noise_source_sha256']['uniform'], corruption_train_only=True,
                                            test_partition_unchanged=True, planted_count=8,
                                            realized_flip_rate=8 / len(noisy)))
        artifact['integrity'] = seal_noise_artifact(artifact, producer='prepare_noise', replay_verified=True)
        return data, artifact

    def test_invalid_reference_is_rejected_before_any_model_fit(self):
        CountingPrior.fits = 0
        with tempfile.TemporaryDirectory() as temp:
            data, artifact = self.fixture(temp)
            with self.assertRaisesRegex(ValueError, 'SimiFeat artifact'):
                execute_cell(data, artifact, output_directory=Path(temp) / 'cell',
                             estimator_factory=CountingPrior, baseline_factory=CountingPrior,
                             downstream_factory=CountingPrior, model_metadata={}, simifeat_artifact={})
            self.assertEqual(CountingPrior.fits, 0)

    def test_cache_only_never_falls_back_to_inference_and_legacy_timing_stays_partial(self):
        CountingPrior.fits = 0
        with tempfile.TemporaryDirectory() as temp:
            data, artifact = self.fixture(temp)
            options = dict(output_directory=Path(temp) / 'cell', estimator_factory=CountingPrior,
                           baseline_factory=CountingPrior, downstream_factory=CountingPrior, model_metadata={})
            with self.assertRaisesRegex(FileNotFoundError, 'inference is disabled'):
                execute_cell(data, artifact, cache_only=True, **options)
            self.assertEqual(CountingPrior.fits, 0)
            first = execute_cell(data, artifact, **options)
            again = execute_cell(data, artifact, preparation_seconds=99., cache_only=True, **options)
            for name in first['arms']:
                self.assertAlmostEqual(first['arms'][name]['pipeline_seconds'] - first['arms'][name]['ranking_seconds'],
                                       again['arms'][name]['pipeline_seconds'] - again['arms'][name]['ranking_seconds'])
            for name in ('backend-oof.json', 'catboost-oof.json'):
                path = Path(temp) / 'cell' / name
                payload = json.loads(path.read_text())
                payload['metadata']['inference_environment'].pop('pipeline_preparation_seconds')
                path.write_text(json.dumps(payload))
            partial = execute_cell(data, artifact, cache_only=True, **options)
            self.assertFalse(partial['cold_pipeline_timing_verified'])
            self.assertIn('original cold source/fold preparation timing', partial['missing'])

    def test_replay_keeps_partial_timing_and_new_simifeat_provenance(self):
        import copy
        from tfm_toolkit.tools.evaluation.label_error_detection.replay_cell import restore_verified_cold_timing
        fresh = {'arms': {'candidate': {'pipeline_seconds': 4., 'ranking_seconds': 1.},
                          'aqua_simifeat': {'pipeline_seconds': 77., 'provenance': {'job_id': 'new-sf'}}}}
        retained = {'cold_pipeline_timing_verified': False, 'metadata': {'job_id': 'old-backend'},
                    'arms': {'candidate': {'pipeline_seconds': 12., 'ranking_seconds': 2.},
                             'aqua_simifeat': {'pipeline_seconds': 88.}}}
        for _ in range(2):
            self.assertFalse(restore_verified_cold_timing(fresh, retained))
            self.assertFalse(retained['cold_pipeline_timing_verified'])
        checked = copy.deepcopy(retained)
        checked['cold_pipeline_timing_verified'] = True
        self.assertTrue(restore_verified_cold_timing(fresh, checked))
        self.assertEqual(fresh['arms']['candidate']['pipeline_seconds'], 11.)
        self.assertEqual(fresh['arms']['aqua_simifeat']['pipeline_seconds'], 77.)
        self.assertEqual(fresh['arms']['aqua_simifeat']['pipeline_timing_source_job'], 'new-sf')

    def test_cached_inference_reused_but_downstream_refits_and_full_scope_stays_unproven(self):
        CountingPrior.fits = 0
        with tempfile.TemporaryDirectory() as temp:
            data, artifact = self.fixture(temp)
            directory = Path(temp) / 'cell'
            options = dict(output_directory=directory, estimator_factory=CountingPrior,
                           baseline_factory=CountingPrior, downstream_factory=CountingPrior,
                           model_metadata={'backend': 'contract_fixture', 'model_version': 'fake', 'execution_mode': 'cpu'})
            result = execute_cell(data, artifact, **options)
            first_fits = CountingPrior.fits
            self.assertEqual(first_fits, 17)  # 5+5 OOF fits, then 2 references + 5 arms.
            self.assertEqual(result['cell_status'], 'partial')
            self.assertFalse(result['full_dataset_coverage'])
            self.assertIn('AQuA SimiFeat', result['missing'])
            self.assertIn('catboost_cleanlab', result['arms'])
            for arm in result['arms'].values():
                self.assertIn('downstream_log_loss', arm)
                self.assertNotIn('ranking_positions', arm)
                self.assertEqual(len(arm['review_positions']), 20)
            again = execute_cell(data, artifact, **options)
            self.assertEqual(CountingPrior.fits - first_fits, 7)
            self.assertEqual(result['cache_sha256'], again['cache_sha256'])
            cached = json.loads((directory / 'backend-oof.json').read_text())
            cached['probabilities'][0] = [.5, .5]
            (directory / 'backend-oof.json').write_text(json.dumps(cached))
            with self.assertRaisesRegex(ValueError, 'integrity hash'):
                execute_cell(data, artifact, **options)

    def test_relabelled_noise_and_unchecked_reference_artifacts_do_not_claim_coverage(self):
        with tempfile.TemporaryDirectory() as temp:
            data, artifact = self.fixture(temp)
            artifact['noise_manifest']['mechanism'] = 'instance_dependent'
            with self.assertRaisesRegex(ValueError, 'source hashes'):
                validate_noise(data, artifact)
            data, artifact = self.fixture(temp)
            artifact['noise_manifest']['mechanism'] = 'class_dependent'
            artifact['noise_manifest']['source_sha256'] = protocol()['noise_source_sha256']['class_dependent']
            artifact['noise_manifest']['transition_matrix'] = [[.95, .05], [.05, .95]]
            artifact['integrity'] = seal_noise_artifact(artifact, producer='prepare_noise', replay_verified=True)
            with self.assertRaisesRegex(ValueError, 'rate calibration'):
                validate_noise(data, artifact)
            from tfm_toolkit.tools.evaluation.label_error_detection._artifact_contracts import validate_reference
            with self.assertRaisesRegex(ValueError, 'source hashes'):
                validate_reference(data, {}, checkpoint_path=None, simifeat=True)

    def test_reference_preprocessing_identity_is_recomputed(self):
        import copy
        import hashlib
        from tfm_toolkit.tools.evaluation.label_error_detection._reference_preprocessing import preprocess_upstream
        from tfm_toolkit.tools.evaluation.label_error_detection._artifact_contracts import validate_reference
        with tempfile.TemporaryDirectory() as temp:
            data, _ = self.fixture(temp)
            frozen = protocol()
            _, preprocessing = preprocess_upstream(data)
            checkpoint = Path(temp) / 'receipt-only.pt'
            checkpoint.write_bytes(b'not training evidence; structural inspection intentionally disabled')
            evidence = dict(source_sha256=frozen['reference_source_sha256'],
                            model_config=dict(frozen['mlp_config'], input_dim=6, epochs=200, layers=[10]),
                            preprocessing=preprocessing, recipe_version='aqua-tabular-reference-v1',
                            data_source_sha256=data.manifest['source_sha256'],
                            training_label_role='original_outer_training_labels', git_commit='a' * 40,
                            device='cpu', job_id='123', versions=frozen['reference_runtime_versions'],
                            reference_checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
            validate_reference(data, evidence, checkpoint_path=checkpoint, simifeat=False)
            rounded = copy.deepcopy(evidence)
            rounded['preprocessing']['scaler_scale'][0] = float(np.nextafter(
                rounded['preprocessing']['scaler_scale'][0], np.inf))
            validate_reference(data, rounded, checkpoint_path=checkpoint, simifeat=False)
            for key, value in [('features_sha256', '0' * 64), ('category_scope', 'all labels'),
                               ('scaler_mean', [0.] * 6)]:
                changed = copy.deepcopy(evidence)
                changed['preprocessing'][key] = value
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, 'transformed features'):
                    validate_reference(data, changed, checkpoint_path=checkpoint, simifeat=False)

    def test_only_explicitly_reviewed_historical_noise_producers_are_replayable(self):
        with tempfile.TemporaryDirectory() as temp:
            data, artifact = self.fixture(temp)
            artifact['integrity']['producer_source_sha256'] = protocol()['reviewed_historical_producers']['prepare_noise'][0]
            validate_noise(data, artifact)
            artifact['integrity']['producer_source_sha256'] = '0' * 64
            with self.assertRaisesRegex(ValueError, 'integrity receipt'):
                validate_noise(data, artifact)

    def test_inference_identity_and_original_hardware_remain_bound_on_replay(self):
        CountingPrior.fits = 0
        with tempfile.TemporaryDirectory() as temp:
            data, artifact = self.fixture(temp)
            model = {'backend': 'contract_fixture', 'model_version': 'fake', 'execution_mode': 'cpu',
                     'runtime_versions': {'torch': 'fixture-runtime-1'}, 'job_id': '100', 'hardware_device': 'fixture-A'}
            options = dict(output_directory=Path(temp) / 'cell', estimator_factory=CountingPrior,
                           baseline_factory=CountingPrior, downstream_factory=CountingPrior)
            execute_cell(data, artifact, model_metadata=model, **options)
            replay = execute_cell(data, artifact, model_metadata=dict(model, job_id='200', hardware_device='fixture-B'), **options)
            self.assertEqual(replay['metadata']['inference_environment']['hardware_device'], 'fixture-A')
            self.assertEqual(replay['metadata']['hardware_device'], 'fixture-A')
            self.assertEqual(replay['metadata']['evaluation_environment']['job_id'], '200')
            self.assertEqual(replay['metadata']['job_id'], '100')
            with self.assertRaisesRegex(ValueError, 'cache identity'):
                execute_cell(data, artifact, model_metadata=dict(model, runtime_versions={'torch': 'fixture-runtime-2'}), **options)

    def test_source_order_truth_counts_and_splits_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            data, artifact = self.fixture(temp)
            artifact['row_ids'] = artifact['row_ids'][::-1]
            with self.assertRaisesRegex(ValueError, 'source IDs'):
                validate_noise(data, artifact)
            artifact['row_ids'] = list(data.train_ids)
            artifact['noise_manifest']['planted_count'] = 7
            with self.assertRaisesRegex(ValueError, 'counts/rates'):
                validate_noise(data, artifact)


if __name__ == '__main__':
    unittest.main()
