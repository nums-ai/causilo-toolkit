import io
import unittest
import pandas as pd
from tfm_toolkit.tools.context.per_query_context_selection.feature_io import feature_schema, encode_features, decode_features


class FeatureIOTests(unittest.TestCase):
    def test_csv_keeps_numeric_categories_literal_na_and_missing_distinct(self):
        training = pd.DataFrame({'category': pd.Series([1, '1', 'N/A', '', None], dtype=object),
                                 'number': [1.1, 2.2, 3.3, 4.4, 5.5]})
        schema = feature_schema(training)
        encoded = encode_features(training, schema)
        restored = pd.read_csv(io.StringIO(encoded.to_csv(index=False)), float_precision='round_trip')
        self.assertEqual(restored.category.iloc[:4].nunique(), 4)
        self.assertTrue(pd.isna(restored.category.iloc[4]))
        pd.testing.assert_series_equal(restored.number, training.number)
        self.assertFalse(pd.api.types.is_numeric_dtype(restored.category))

    def test_query_encoding_uses_only_declared_training_schema(self):
        training = pd.DataFrame({'category': pd.Series([1., 2.], dtype='category'), 'flag': [True, False]})
        schema = feature_schema(training)
        query = pd.DataFrame({'category': ['unseen'], 'flag': [True]})
        encoded = encode_features(query, schema)
        self.assertEqual(schema['columns'], {'category': 'categorical', 'flag': 'categorical'})
        self.assertIn('unseen', encoded.category.iloc[0])
        self.assertEqual(encode_features(pd.DataFrame({'category': [1], 'flag': [True]}), schema).category.iloc[0],
                         encode_features(training, schema).category.iloc[0])

    def test_rejects_unsupported_or_changed_schema(self):
        training = pd.DataFrame({'category': ['a'], 'number': [1.]})
        schema = feature_schema(training)
        with self.assertRaises(ValueError):
            encode_features(pd.DataFrame({'category': [['a']], 'number': [1.]}), schema)
        with self.assertRaises(ValueError):
            encode_features(pd.DataFrame({'category': ['a'], 'number': ['1']}), schema)
        with self.assertRaises(ValueError):
            encode_features(training.drop(columns='number'), schema)

    def test_restores_source_categories_and_keeps_unseen_query_distinct_from_missing(self):
        training = pd.DataFrame({'category': pd.Categorical(['b', 'a', None], categories=['a', 'b', 'unseen'])})
        schema = feature_schema(training)
        self.assertEqual(len(schema['training_category_orders']['category']), 2)
        restored = decode_features(encode_features(training, schema), schema, training=True)
        self.assertEqual(restored.category.cat.categories.tolist(), ['a', 'b'])
        query = pd.DataFrame({'category': ['unseen', 'N/A', '', None]})
        decoded = decode_features(encode_features(query, schema), schema)
        self.assertEqual(decoded.category.iloc[:3].tolist(), ['unseen', 'N/A', ''])
        self.assertTrue(pd.isna(decoded.category.iloc[3]))
