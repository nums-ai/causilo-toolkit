import unittest

import numpy as np
import pandas as pd

from tfm_toolkit.tools.interpretation.per_prediction_feature_attribution import ExactShapley, PermutationShapley, ReplacementGame, validate_batch_game
from tfm_toolkit.tools.interpretation.per_prediction_feature_attribution.benchmark import metrics


class AttributionTest(unittest.TestCase):
    def setUp(self):
        self.background = pd.DataFrame({"a": [0., 2.], "b": [0., 4.], "dummy": [1., 1.]})
        self.query = pd.DataFrame({"a": [3.], "b": [6.], "dummy": [1.]})

    def test_correlated_linear_closed_form(self):
        def predict(x):
            return x.a * 2 - x.b
        result = ExactShapley(predict, self.background).explain(self.query)
        np.testing.assert_allclose(result.values, [4., -4., 0.], atol=1e-12)
        self.assertEqual(result.prediction, 0.)
        self.assertAlmostEqual(result.residual, 0.)
        self.assertEqual(result.scored_rows, 16)

    def test_interaction_donor_correlation_and_batch_parity(self):
        def predict(x):
            return x.a * x.b
        small = ExactShapley(predict, self.background, batch_size=1).explain(self.query)
        large = ExactShapley(predict, self.background, batch_size=1024).explain(self.query)
        # v(empty)=4, v(a)=6, v(b)=6, v(ab)=18: phi=(7,7,0).
        np.testing.assert_allclose(large.values, [7., 7., 0.])
        np.testing.assert_allclose(small.values, large.values)
        self.assertEqual(large.baseline, 4.)
        self.assertLess(large.requests, small.requests)

    def test_categorical_dtypes_and_duplicate_indexes(self):
        background = pd.DataFrame({"cat": pd.Categorical(["a", "b"]), "x": [1., 3.]}, index=[2, 2])
        def predict(x):
            self.assertIsInstance(x.cat.dtype, pd.CategoricalDtype)
            return (x.cat == "b").astype(float) + x.x
        result = ExactShapley(predict, background).explain(background.iloc[[1]])
        np.testing.assert_allclose(result.values, [.5, 1.])
        self.assertEqual(result.prediction, 4.)

    def test_invalid_predictor_and_inputs(self):
        for predict in (lambda x: np.ones(len(x)),
                        lambda x: pd.Series(np.nan, index=x.index),
                        lambda x: pd.Series(1., index=np.arange(len(x)) + 10)):
            with self.assertRaises(ValueError):
                ExactShapley(predict, self.background).explain(self.query)
        with self.assertRaises(ValueError):
            ReplacementGame(lambda x: x.a, self.background, self.query.iloc[:0])
        with self.assertRaises(ValueError):
            ExactShapley(lambda x: x.a, self.background, max_features=2)

    def test_permutation_reuse_preserves_game(self):
        def predict(x):
            return x.a * x.b + x.a
        cached = PermutationShapley(predict, self.background, permutations=8).explain(self.query)
        control = PermutationShapley(predict, self.background, permutations=8, reuse=False).explain(self.query)
        oracle = ExactShapley(predict, self.background).explain(self.query)
        np.testing.assert_allclose(cached.values, control.values, atol=1e-12)
        np.testing.assert_allclose(cached.values, oracle.values, atol=1e-12)
        self.assertLess(cached.scored_rows, control.scored_rows)
        self.assertAlmostEqual(cached.residual, 0.)

    def test_background_snapshot_and_no_cross_query_cache(self):
        background = self.background.copy()
        explain = ExactShapley(lambda x: x.a, background)
        background.loc[:, "a"] = 100.
        first = explain.explain(self.query)
        query = self.query.copy()
        query.loc[:, "a"] = 5.
        second = explain.explain(query)
        self.assertEqual(first.baseline, 1.)
        self.assertEqual(second.prediction, 5.)
        self.assertEqual(first.scored_rows, second.scored_rows)

    def test_signed_error_near_zero_and_ranking(self):
        result = metrics([-3., 2., 1.], [3., 2., 1.], 6., 0.)
        self.assertEqual(result["normalized_l1"], 1.)
        self.assertEqual(result["top3_ndcg"], 1.)
        self.assertAlmostEqual(result["direction_agreement"], 2 / 3)
        near_zero = metrics([1e-9, 0.], [0., 0.], 0., 0.)
        self.assertTrue(near_zero["near_zero"])
        self.assertEqual(near_zero["absolute_l1"], 1e-9)
        self.assertLess(metrics([1., 2., 3.], [3., 2., 1.], 6., 0.)["top3_ndcg"], 1.)

    def test_complete_sampled_table_uses_exact_weights(self):
        background = pd.DataFrame(np.zeros((2, 3)), columns=list("abc"))
        query = pd.DataFrame(np.ones((1, 3)), columns=list("abc"))
        def predict(x):
            return x.a * x.b * x.c
        oracle = ExactShapley(predict, background).explain(query)
        for reuse in (True, False):
            result = PermutationShapley(predict, background, permutations=32, reuse=reuse).explain(query)
            np.testing.assert_allclose(result.values, oracle.values, atol=1e-12)

    def test_categorical_code_order_cannot_silently_change_game(self):
        background = pd.DataFrame({"cat": pd.Categorical(["a", "b"], categories=["a", "b"])})
        query = pd.DataFrame({"cat": pd.Categorical(["a"], categories=["b", "a"])})
        with self.assertRaises(ValueError):
            ExactShapley(lambda x: x.cat.cat.codes, background).explain(query)

    def test_mixed_mask_parity_detects_batch_dependent_predictor(self):
        def predict(frame):
            return pd.Series(frame.a.mean(), index=frame.index)
        identical = pd.concat([self.query] * 8, ignore_index=True)
        np.testing.assert_allclose(predict(identical), predict(self.query).iloc[0])
        result = validate_batch_game(predict, self.background, self.query, samples=8)
        self.assertFalse(result["passed"])
        self.assertGreater(result["max_absolute_error"], 0.)

    def test_mixed_mask_parity_preserves_categorical_schema(self):
        background = pd.DataFrame({"cat": pd.Categorical(["a", "b"]), "x": [1., 3.]})
        def predict(frame):
            pd.testing.assert_series_equal(frame.dtypes, background.dtypes)
            return (frame.cat == "b").astype(float) * frame.x
        result = validate_batch_game(predict, background, background.iloc[[1]], samples=8)
        self.assertTrue(result["passed"])
        self.assertEqual(result["scored_rows"], 16)
        self.assertEqual(result["requests"], 9)

    def test_full_width_game_handles_numpy_masks_beyond_machine_word_width(self):
        columns = [f"x{j}" for j in range(68)]
        background = pd.DataFrame(np.zeros((2, 68)), columns=columns)
        query = pd.DataFrame(np.ones((1, 68)), columns=columns)
        game = ReplacementGame(lambda frame: frame.sum(axis=1), background, query)
        np.testing.assert_allclose(game([np.int64(0), np.int64(1), 1 << 67]), [0., 1., 1.])

    def test_default_explains_singleton_prediction_without_batch_separability(self):
        def batch_dependent(frame):
            return pd.Series(frame.a.mean(), index=frame.index)
        result = ExactShapley(batch_dependent, self.background).explain(self.query)
        self.assertEqual(result.prediction, 3.)
        self.assertEqual(result.baseline, 1.)
        np.testing.assert_allclose(result.values, [2., 0., 0.])

    def test_received_prediction_must_match_callable_and_full_mask(self):
        def batch_dependent(frame):
            return pd.Series(frame.a.mean(), index=frame.index)
        for constructor in (ExactShapley, PermutationShapley):
            with self.assertRaisesRegex(ValueError, "received prediction"):
                constructor(batch_dependent, self.background).explain(self.query, expected_prediction=2.)
            with self.assertRaisesRegex(ValueError, "full coalition"):
                constructor(batch_dependent, self.background, batch_size=1024).explain(self.query, expected_prediction=3.)
            result = constructor(batch_dependent, self.background).explain(self.query, expected_prediction=3.)
            self.assertEqual(result.prediction, 3.)
            self.assertAlmostEqual(result.residual, 0.)


if __name__ == "__main__":
    unittest.main()
