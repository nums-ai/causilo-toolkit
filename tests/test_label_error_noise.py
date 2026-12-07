import unittest

import numpy as np
import pandas as pd

from tfm_toolkit.tools.evaluation.label_error_detection.noise import (
    calibrated_class_matrix, inject_train_only,
)


class RandomFlip:
    def add_noise(self, X, y):
        selected = np.random.choice(len(y), 3, replace=False)
        y[selected] = 1 - y[selected]
        return X, y


class NoiseContracts(unittest.TestCase):
    def test_class_dependent_expected_rate_and_direction(self):
        y = pd.Series([0] * 70 + [1] * 20 + [2] * 10)
        for rate in (.05, .15):
            matrix = calibrated_class_matrix(y, rate)
            np.testing.assert_allclose(matrix.sum(axis=0), 1)
            self.assertAlmostEqual(np.average(1 - matrix.diagonal(), weights=[70, 20, 10]), rate)
            self.assertGreater(1 - matrix[2, 2], 1 - matrix[0, 0])
            self.assertEqual(matrix[2, 0], 0)

    def test_train_only_replay_and_rng_preservation(self):
        X = pd.DataFrame({'a': range(20)})
        y = pd.Series([0, 1] * 10)
        Xt, yt = pd.DataFrame({'a': [21, 22]}), pd.Series([0, 1])
        np.random.seed(17)
        expected = np.random.random()
        np.random.seed(17)
        first = inject_train_only(X, y, Xt, yt, noise=RandomFlip(), seed=42, source_manifest={})
        self.assertEqual(np.random.random(), expected)
        second = inject_train_only(X, y, Xt, yt, noise=RandomFlip(), seed=42, source_manifest={})
        pd.testing.assert_series_equal(first.observed_labels, second.observed_labels)
        self.assertEqual(first.planted_mask.sum(), 3)
        self.assertEqual(yt.tolist(), [0, 1])
        self.assertEqual(y.tolist(), [0, 1] * 10)
        self.assertTrue(first.manifest['test_partition_unchanged'])

    def test_reject_feature_corruption(self):
        class Bad:
            def add_noise(self, X, y):
                X[0] = 99
                return X, y
        X, y = pd.DataFrame({'a': range(20)}), pd.Series([0, 1] * 10)
        with self.assertRaisesRegex(RuntimeError, 'training features'):
            inject_train_only(X, y, X.copy(), y.copy(), noise=Bad(), seed=42, source_manifest={})


if __name__ == '__main__':
    unittest.main()
