"""Public imputation contract: preservation and held-out isolation."""
import unittest

import numpy as np
import pandas as pd

from tfm_toolkit import Predictor
from tfm_toolkit.tools.data.missing_value_imputation import MissingValueImputer


class RecordingBackend:
    def __init__(self, task, calls):
        self.task, self.calls = task, calls

    def prepare(self, X, y):
        self.calls.append((X.copy(), y.copy()))
        value = y.mean() if self.task == 'regression' else y.mode().iloc[0]
        return lambda query: pd.Series(value, index=query.index)


class ImputationTests(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.factory = lambda task: Predictor(backend=RecordingBackend(task, self.calls))
        self.train = pd.DataFrame({'x': [1., np.nan, 3., 4.],
                                   'kind': pd.Categorical(['a', 'b', None, 'a'])})

    def test_observed_preservation_and_train_only_context(self):
        original = self.train.copy(deep=True)
        imputer = MissingValueImputer(self.factory, n_iter=2).fit(self.train)
        query = pd.DataFrame({'x': [999., np.nan, 5.],
                              'kind': pd.Categorical([None, 'b', 'a'], categories=['a', 'b'])},
                             index=[9, 9, 1])
        saved_calls = len(self.calls)
        output = imputer.transform(query)
        self.assertFalse(output.isna().any().any())
        self.assertTrue(output.index.equals(query.index))
        for col in query:
            pd.testing.assert_series_equal(output[col][query[col].notna()],
                                           query[col][query[col].notna()])
        pd.testing.assert_frame_equal(original, self.train)
        self.assertEqual(len(self.calls), saved_calls)
        for context, labels in self.calls:
            self.assertNotIn(labels.name, context.columns)
            pd.testing.assert_series_equal(labels, original[labels.name].dropna())
            self.assertFalse(context.isna().any().any())
            self.assertNotIn(999., context.to_numpy())
        # Reordering or batching held-out rows cannot change frozen context.
        pd.testing.assert_frame_equal(output.iloc[[2, 0, 1]], imputer.transform(query.iloc[[2, 0, 1]]))

    def test_single_column_constant_boolean_and_nullable(self):
        for series in [pd.Series([True, None, True], dtype='boolean'),
                       pd.Series([1, None, 1], dtype='Int64')]:
            frame = pd.DataFrame({'a': series})
            output = MissingValueImputer(self.factory).fit_transform(frame)
            self.assertFalse(output.isna().any().any())
            self.assertEqual(output.iloc[0, 0], frame.iloc[0, 0])
        self.assertEqual(len(self.calls), 0)

    def test_explicit_failures(self):
        with self.assertRaisesRegex(ValueError, 'no observed'):
            MissingValueImputer(self.factory).fit(pd.DataFrame({'empty': [np.nan]}))
        with self.assertRaisesRegex(ValueError, 'before transform'):
            MissingValueImputer(self.factory).transform(self.train)
        fitted = MissingValueImputer(self.factory).fit(self.train)
        with self.assertRaisesRegex(ValueError, 'columns'):
            fitted.transform(self.train[['kind', 'x']])
        with self.assertRaisesRegex(ValueError, 'unseen'):
            fitted.transform(pd.DataFrame({'x': [np.nan], 'kind': ['new']}))
        with self.assertRaisesRegex(ValueError, 'positive integer'):
            MissingValueImputer(self.factory, n_iter=True)

    def test_invalid_predictions_do_not_silently_fallback(self):
        class Bad:
            def prepare(self, X, y):
                return lambda query: pd.Series(np.nan, index=query.index)
        with self.assertRaisesRegex(ValueError, 'returned missing'):
            MissingValueImputer(lambda task: Predictor(backend=Bad())).fit(self.train)


class MetricTests(unittest.TestCase):
    def test_masked_column_normalization_and_degenerate_columns(self):
        from tfm_toolkit.tools.data.missing_value_imputation.metrics import columnwise_nrmse
        truth = np.array([[0., 1., 2.], [2., 1., 2.], [999., 1., 2.]])
        prediction = truth.copy()
        prediction[:2, 0] += 1
        prediction[:, 1] += 1
        prediction[2, 0] = -999.  # observed cells do not enter the metric
        mask = np.ones(truth.shape, dtype=bool)
        mask[2, 0] = False
        result = columnwise_nrmse(truth, prediction, mask)
        self.assertAlmostEqual(result['nrmse'], .5)  # scores [1, exact 0]; skip constant mismatch
        self.assertEqual(result['scored_columns'], 2)
        self.assertEqual(result['skipped_columns'], 1)

    def test_low_variance_tolerance_and_empty_score_are_explicit(self):
        from tfm_toolkit.tools.data.missing_value_imputation.metrics import columnwise_nrmse
        truth = np.ones((2, 1), dtype=np.float32)
        mask = np.ones((2, 1), dtype=bool)
        result = columnwise_nrmse(truth, truth + .0001, mask)
        self.assertEqual(result['nrmse'], 0.)
        self.assertTrue(result['scorable'])
        skipped = columnwise_nrmse(truth, truth + 1., mask)
        self.assertEqual(skipped['nrmse'], 0.)
        self.assertFalse(skipped['scorable'])


if __name__ == '__main__':
    unittest.main()
