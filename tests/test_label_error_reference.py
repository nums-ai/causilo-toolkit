"""Small preprocessing and safety contracts; no local Torch or model execution."""
from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd

from tfm_toolkit.tools.evaluation.label_error_detection.aqua_reference import (
    load_selected_source, preprocess_upstream,
)


class ReferenceContracts(unittest.TestCase):
    def test_original_outer_feature_vocab_and_training_only_scaler(self):
        train = pd.DataFrame({'numeric': np.arange(120), 'category': ['z'] * 60 + ['a'] * 60})
        test = pd.DataFrame({'numeric': [10000] * 20, 'category': ['b'] * 20})
        data = SimpleNamespace(X_train=train, X_test=test, manifest={'dataset': 'car_evaluation'})
        values, receipt = preprocess_upstream(data)
        self.assertEqual(receipt['category_vocabularies']['category'], ['a', 'b', 'z'])
        self.assertEqual(values.dtype, np.float32)
        np.testing.assert_allclose(values.mean(axis=0), 0, atol=1e-6)
        self.assertAlmostEqual(receipt['scaler_mean'][0], 59.5)
        self.assertEqual(receipt['category_scope'], 'original outer train and test features')
        data.manifest['dataset'] = 'adult'
        _, adult_receipt = preprocess_upstream(data)
        self.assertEqual(adult_receipt['category_vocabularies']['category'], ['a', 'z'])
        self.assertEqual(train.category.iloc[0], 'z')
        self.assertEqual(test.numeric.iloc[0], 10000)

    def test_reference_models_cannot_execute_on_mac_control_host(self):
        with self.assertRaisesRegex(RuntimeError, 'remote Linux'):
            load_selected_source('/not/a/source/checkout')


if __name__ == '__main__':
    unittest.main()
