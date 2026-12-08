"""Small fake-predictor contracts; no CatBoost fitting or model inference."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from tfm_toolkit.tools.context.per_query_context_selection import leaf_tuning


class LeafTuningTests(unittest.TestCase):
    def setUp(self):
        self.X = pd.DataFrame({"x": range(8)}, index=range(100, 108))
        self.y = pd.Series(np.arange(8) % 2, index=self.X.index)
        self.folds = [([0, 1], [2, 3]), ([0, 1, 2, 3], [4, 5])]
        self.created, self.fitted, self.predicted = [], [], []

    def factory(self, policy):
        owner = self
        class Predictor:
            def fit(self, X, y):
                owner.fitted.append((policy, X.copy(), y.copy()))
            def predict(self, X):
                owner.predicted.append(("predict", X.copy()))
                error = {(64, 4): .4, (64, 6): .3, (128, 4): .1, (128, 6): .2}.get(
                    (policy.options["iterations"], policy.options["depth"]), .5)
                return pd.Series(error, index=X.index)
            def predict_proba(self, X):
                owner.predicted.append(("predict_proba", X.copy()))
                return pd.DataFrame({0: .4, 1: .6}, index=X.index)
        predictor = Predictor()
        self.created.append((policy, predictor))
        return predictor

    def tune(self, **options):
        return leaf_tuning.tune_leaf_parameters(self.X, self.y, n_neighbors=1,
            predictor_factory=options.pop("predictor_factory", self.factory), folds=self.folds,
            score=options.pop("score", lambda y, prediction: float(prediction.iloc[0])), **options)

    def test_full_default_grid_fresh_fold_fits_and_single_query_scoring(self):
        result = self.tune()
        self.assertEqual(result["family"], "leaf")
        self.assertEqual(result["selected"], "leaf_000002")
        self.assertEqual(result["selected_configuration"]["iterations"], 128)
        self.assertEqual(result["selected_configuration"]["depth"], 4)
        self.assertEqual(result["selected_configuration"]["seed"], 42)
        self.assertEqual(result["selected_configuration"]["thread_count"], 1)
        self.assertEqual(result["query_batch_size"], 1)
        self.assertEqual([(config["iterations"], config["depth"]) for config in result["configurations"].values()],
                         list(leaf_tuning.DEFAULT_LEAF_GRID))
        self.assertEqual(len(self.created), 8)
        self.assertEqual(len({id(policy) for policy, _ in self.created}), 8)
        self.assertEqual(len({id(predictor) for _, predictor in self.created}), 8)
        for i, (policy, X, y) in enumerate(self.fitted):
            train = self.folds[i % 2][0]
            self.assertTrue(X.equals(self.X.iloc[train]))
            self.assertTrue(y.equals(self.y.iloc[train]))
            self.assertEqual(policy.n_neighbors, 1)
            self.assertFalse(policy.classification)
        for candidate, scores in result["candidates"].items():
            self.assertIn(candidate, result["configurations"])
            self.assertEqual(len(scores["fold_errors"]), 2)
            self.assertGreaterEqual(scores["geometric_error"], 0)
        self.assertTrue(all(len(X) == 1 for _, X in self.predicted))
        self.assertEqual(set(pd.concat([X for _, X in self.predicted]).index), {102, 103, 104, 105})
        result["selected_configuration"]["depth"] = 1
        self.assertEqual(result["configurations"][result["selected"]]["depth"], 4)

    def test_explicit_policy_options_are_fixed_for_every_candidate(self):
        eligibility = lambda query: np.ones(2, dtype=bool)
        options = {"seed": 17, "thread_count": 2, "eligibility": eligibility}
        result = self.tune(policy_options=options, classification=True)
        self.assertEqual(options, {"seed": 17, "thread_count": 2, "eligibility": eligibility})
        for policy, _ in self.created:
            self.assertEqual(policy.options["random_seed"], 17)
            self.assertEqual(policy.options["thread_count"], 2)
            self.assertIs(policy.eligibility, eligibility)
            self.assertTrue(policy.classification)
        self.assertTrue(all(config["eligibility"] is eligibility for config in result["configurations"].values()))

    def test_forthcoming_tie_option_is_forwarded_without_shared_edits(self):
        real_leaf = leaf_tuning.LeafContext
        def compatible_leaf(*args, tie_by_index=False, **kwargs):
            policy = real_leaf(*args, **kwargs)
            policy.tie_by_index = tie_by_index
            return policy
        with patch.object(leaf_tuning, "LeafContext", compatible_leaf):
            result = self.tune(policy_options={"tie_by_index": True})
        self.assertTrue(all(policy.tie_by_index for policy, _ in self.created))
        self.assertTrue(result["selected_configuration"]["tie_by_index"])

    def test_invalid_complete_grids_and_options_fail_before_any_factory(self):
        for grid in ([], None, [(64,)], [(64, 4, 6)], [(64, 4), (0, 6)], [(64, 4), (64, 17)],
                     [(64, 4), (64, 0)], [(64, 4), (True, 6)], [(64, 4), (64, 4.)]):
            with self.subTest(grid=grid), self.assertRaises(ValueError):
                self.tune(grid=grid)
            self.assertEqual(self.created, [])
        for options in ({"n_neighbors": 2}, {"classification": True}, {"iterations": 128}, {"depth": 4},
                        {"thread_count": 0}, {"thread_count": -1}, {"thread_count": True},
                        {"seed": -1}, {"seed": True}, {"eligibility": [True]}, {"tie_by_index": 1}, {"unknown": 1}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.tune(policy_options=options)
            self.assertEqual(self.created, [])
        with self.assertRaises(ValueError):
            self.tune(classification="yes")
        self.assertEqual(self.created, [])

    def test_probability_path_and_grid_order_ties(self):
        scored = []
        def score(y, prediction):
            self.assertTrue(y.index.equals(prediction.index))
            self.assertEqual(list(prediction.columns), [0, 1])
            scored.append((y, prediction))
            return .2
        result = self.tune(classification=True, prediction_method="predict_proba",
                           grid=((128, 6), (64, 4)), score=score)
        self.assertEqual(result["selected"], "leaf_000000")
        self.assertEqual(result["selected_configuration"]["iterations"], 128)
        self.assertEqual(len(scored), 4)
        self.assertTrue(all(method == "predict_proba" and len(X) == 1 for method, X in self.predicted))

    def test_factory_failures_reused_predictors_and_invalid_scores_propagate(self):
        def failing(policy):
            if policy.options["iterations"] == 128:
                raise RuntimeError("declared leaf candidate failed")
            return self.factory(policy)
        with self.assertRaisesRegex(RuntimeError, "declared leaf candidate failed"):
            self.tune(predictor_factory=failing)
        same = self.factory(leaf_tuning.LeafContext(1))
        with self.assertRaisesRegex(ValueError, "fresh predictors"):
            self.tune(predictor_factory=lambda policy: same)
        with self.assertRaisesRegex(ValueError, "Invalid inner-validation error"):
            self.tune(score=lambda y, prediction: np.nan)
        with self.assertRaisesRegex(ValueError, "Invalid inner-validation error"):
            self.tune(score=lambda y, prediction: -1.)

    def test_non_iid_boundaries_and_row_alignment_validated_before_fit(self):
        with self.assertRaisesRegex(ValueError, "group identities"):
            self.tune(regime="grouped")
        with self.assertRaisesRegex(ValueError, "timestamps"):
            self.tune(regime="temporal")
        with self.assertRaisesRegex(ValueError, "group boundaries"):
            self.tune(regime="grouped", groups=np.ones(8))
        with self.assertRaisesRegex(ValueError, "follow training strictly"):
            self.tune(regime="temporal", times=-np.arange(8))
        with self.assertRaisesRegex(ValueError, "aligned row identities"):
            leaf_tuning.tune_leaf_parameters(self.X, self.y.reset_index(drop=True), n_neighbors=1,
                predictor_factory=self.factory, folds=self.folds, score=lambda y, prediction: .1)
        self.assertEqual(self.created, [])
        grouped = self.tune(regime="grouped", groups=np.repeat(np.arange(4), 2))
        self.assertEqual(grouped["regime"], "grouped")
        temporal = self.tune(regime="temporal", times=np.arange(8))
        self.assertEqual(temporal["regime"], "temporal")
        self.assertEqual(temporal["folds"][0], {"train": [0, 1], "validation": [2, 3]})


if __name__ == "__main__":
    unittest.main()
