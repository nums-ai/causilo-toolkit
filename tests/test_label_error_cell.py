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
                                            mechanism='uniform', corruption_train_only=True,
                                            test_partition_unchanged=True, planted_count=8,
                                            realized_flip_rate=8 / len(noisy)))
        return data, artifact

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
