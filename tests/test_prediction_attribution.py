import unittest
from itertools import permutations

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
        np.testing.assert_allclose(oracle.values, [1 / 3] * 3, atol=1e-12)
        for reuse in (True, False):
            result = PermutationShapley(predict, background, permutations=32, reuse=reuse).explain(query)
            np.testing.assert_allclose(result.values, oracle.values, atol=1e-12)

    def test_exact_weights_match_independent_complete_permutation_definition(self):
        table = np.array([0., .2, -.4, .7, 1.1, -.8, .5, 1.7,
                          -.3, .9, 1.4, -1.2, .6, 2., -.1, 1.3])
        truth = np.zeros(4)
        orders = list(permutations(range(4)))
        for order in orders:
            mask = 0
            for feature in order:
                previous = mask
                mask |= 1 << feature
                truth[feature] += table[mask] - table[previous]
        truth /= len(orders)
        background = pd.DataFrame(np.zeros((1, 4)), columns=list("abcd"))
        query = pd.DataFrame(np.ones((1, 4)), columns=background.columns)
        def predict(frame):
            masks = frame.to_numpy(dtype=int) @ (1 << np.arange(4))
            return pd.Series(table[masks], index=frame.index)
        result = ExactShapley(predict, background, batch_size=16).explain(query)
        np.testing.assert_allclose(result.values, truth, atol=1e-12)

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


class TypedNumericMaskingTests(unittest.TestCase):
    @staticmethod
    def naive(background, query, mask):
        # Independent cell-wise construction, with no NumPy row conversion.
        expected = background.copy(deep=True)
        for column in range(len(background.columns)):
            if mask & (1 << column):
                for row in range(len(background)):
                    expected.iat[row, column] = query.iat[0, column]
        return expected

    def assert_all_masks(self, background, query):
        before_background, before_query = background.copy(deep=True), query.copy(deep=True)
        game = ReplacementGame(lambda frame: self.fail("mask construction must not score"), background, query)
        for mask in range(2**len(background.columns)):
            with self.subTest(mask=mask):
                expected = self.naive(before_background, before_query, mask)
                actual = game.masked_rows(mask)
                pd.testing.assert_frame_equal(actual, expected, check_exact=True)
                for column in actual.columns:
                    dtype = actual[column].dtype
                    if isinstance(dtype, np.dtype) and dtype.kind == "f":
                        # Include signed zeros and NaN bit patterns, not just numeric equality.
                        np.testing.assert_array_equal(actual[column].to_numpy().view(f"u{dtype.itemsize}"),
                                                      expected[column].to_numpy().view(f"u{dtype.itemsize}"))
        pd.testing.assert_frame_equal(background, before_background, check_exact=True)
        pd.testing.assert_frame_equal(query, before_query, check_exact=True)
        self.assertEqual((game.requests, game.scored_rows), (0, 0))

    def test_homogeneous_numeric_all_subsets(self):
        for dtype in ("uint64", "int64", "float32", "float64", "bool"):
            with self.subTest(dtype=dtype):
                array = np.array([[0, 1, 2], [2, 3, 4]], dtype=dtype)
                background = pd.DataFrame(array, columns=pd.Index([3, 1, 2], name="players"),
                                          index=pd.Index([7, 7], name="donors"))
                query = pd.DataFrame(np.array([[1, 2, 3]], dtype=dtype), columns=background.columns,
                                     index=[99])
                self.assert_all_masks(background, query)

    def test_interleaved_numeric_dtypes_never_promote_large_uint64(self):
        background = pd.DataFrame({
            "u0": np.array([2**63 + 1, 2**64 - 1], dtype="uint64"),
            "float64": np.array([-0., np.nan], dtype="float64"),
            "u1": np.array([2**53 + 1, 2**53 + 3], dtype="uint64"),
            "float32": np.array([np.nan, -0.], dtype="float32"),
            "bool": np.array([True, False]), "signed": np.array([-2**63, 3], dtype="int64")})
        background.index = pd.Index([8, 8], name="donors")
        query = pd.DataFrame({"u0": np.array([2**64 - 3], dtype="uint64"),
            "float64": np.array([-0.], dtype="float64"),
            "u1": np.array([2**63 + 7], dtype="uint64"),
            "float32": np.array([np.nan], dtype="float32"),
            "bool": np.array([False]), "signed": np.array([2**63 - 1], dtype="int64")}, index=[99])
        self.assert_all_masks(background, query)

    def test_extension_categorical_timezone_missing_and_objects_keep_fallback_semantics(self):
        background = pd.DataFrame({
            "float32": np.array([1., np.nan], dtype="float32"),
            "nullable": pd.array([1, pd.NA], dtype="Int64"),
            "category": pd.Categorical(["b", None], categories=["b", "a", "unused"], ordered=True),
            "object": pd.Series([None, "hello"], dtype=object),
            "timezone": pd.to_datetime(["2025-01-01", None], utc=True).tz_convert("Asia/Seoul"),
            "string": pd.array(["first", pd.NA], dtype="string"),
            "bool": np.array([True, False])})
        background.index = pd.Index([5, 5], name="donors")
        query = background.iloc[[0]].copy()
        query["nullable"] = pd.array([pd.NA], dtype="Int64")
        query["category"] = pd.Categorical(["a"], categories=["b", "a", "unused"], ordered=True)
        query["timezone"] = pd.to_datetime(["2026-02-03"], utc=True).tz_convert("Asia/Seoul")
        self.assert_all_masks(background, query)

    def test_game_and_returned_frames_keep_independent_snapshots(self):
        background = pd.DataFrame({"u": np.array([2**63 + 1, 2**63 + 3], dtype="uint64"),
                                   "f": np.array([1., 2.], dtype="float32")})
        background.attrs = {"metadata": {"tags": ["original"]}}
        query = background.iloc[[1]].copy()
        frozen_background, frozen_query = background.copy(deep=True), query.copy(deep=True)
        game = ReplacementGame(lambda frame: frame.f, background, query)
        background.iat[0, 0] = np.uint64(2**63 + 9)
        query.iat[0, 1] = np.float32(99.)
        block = game.masked_rows(1)
        block.iat[0, 0] = np.uint64(0)
        block.attrs["metadata"]["tags"].append("mutated result")
        pd.testing.assert_frame_equal(game.masked_rows(1), self.naive(frozen_background, frozen_query, 1),
                                      check_exact=True)
        pd.testing.assert_frame_equal(game.background, frozen_background, check_exact=True)
        pd.testing.assert_frame_equal(game.query, frozen_query, check_exact=True)



if __name__ == "__main__":
    unittest.main()
