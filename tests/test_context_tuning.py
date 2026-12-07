"""Small offline tuning contracts with fake predictor factories."""

import unittest

import numpy as np
import pandas as pd

from tfm_toolkit.tools.context.per_query_context_selection.tuning import (
    DEFAULT_FUSION_GRID, DEFAULT_MIXED_GRID, tune_fusion_weights, tune_mixed_weights,
)


class TuningTests(unittest.TestCase):
    def setUp(self):
        self.X = pd.DataFrame({'x': range(8)}, index=range(100, 108))
        self.y = pd.Series(np.arange(8) % 2, index=self.X.index)
        self.folds = [([0, 1], [2, 3]), ([0, 1, 2, 3], [4, 5])]
        self.created = []
        self.fitted = []
        self.predicted = []

    def factory(self, policy):
        owner = self
        class Predictor:
            def fit(self, X, y):
                owner.fitted.append((policy, X.copy(), y.copy()))
            def predict(self, X):
                owner.predicted.append(('predict', X.copy()))
                value = getattr(policy, 'numeric_weight', getattr(policy, 'fusion_weight', 0))
                return pd.Series(value, index=X.index)
            def predict_proba(self, X):
                owner.predicted.append(('predict_proba', X.copy()))
                return pd.DataFrame({0: .4, 1: .6}, index=X.index)
        predictor = Predictor()
        self.created.append((policy, predictor))
        return predictor

    def run_tuning(self, function=tune_mixed_weights, **options):
        return function(self.X, self.y, n_neighbors=1, predictor_factory=self.factory,
                        folds=self.folds, score=lambda y, p: float(p.iloc[0]), **options)

    def test_complete_scores_fresh_policies_and_training_fold_boundaries(self):
        result = self.run_tuning()
        self.assertEqual(len(result['candidates']), len(DEFAULT_MIXED_GRID))
        self.assertEqual(result['selected'], 'mixed_000000')
        self.assertEqual(result['selected_configuration']['numeric_weight'], 1)
        self.assertEqual(result['query_batch_size'], 1)
        self.assertEqual(len(self.created), 8)
        self.assertEqual(len({id(p) for p, _ in self.created}), 8)
        self.assertEqual(len({id(p) for _, p in self.created}), 8)
        for i, (_, X, y) in enumerate(self.fitted):
            train = self.folds[i % 2][0]
            self.assertTrue(X.equals(self.X.iloc[train]))
            self.assertTrue(y.equals(self.y.iloc[train]))
        for name, scores in result['candidates'].items():
            self.assertEqual(len(scores['fold_errors']), 2)
            self.assertIn(name, result['configurations'])
        self.assertTrue(all(len(X) == 1 for _, X in self.predicted))
        # Neither outer labels nor features are arguments: only the supplied
        # source training frame is sliced for fitting and held-out scoring.
        self.assertEqual(set(pd.concat([X for _, X in self.predicted]).index), {102, 103, 104, 105})

    def test_fusion_grid_and_fixed_policy_options(self):
        result = self.run_tuning(tune_fusion_weights,
                                policy_options={'numeric_weight': 2, 'seed': 11, 'thread_count': 1})
        self.assertEqual(result['selected_configuration']['fusion_weight'], .25)
        self.assertEqual([c['fusion_weight'] for c in result['configurations'].values()], list(DEFAULT_FUSION_GRID))
        self.assertTrue(all(p.mixed.numeric_weight == 2 and p.leaf.options['random_seed'] == 11
                            for p, _ in self.created))

    def test_probability_path_single_query_and_label_alignment(self):
        scored = []
        def score(y, p):
            scored.append((y, p))
            self.assertTrue(y.index.equals(p.index))
            return .2
        result = tune_fusion_weights(
            self.X, self.y, n_neighbors=1, predictor_factory=self.factory,
            folds=self.folds, score=score, prediction_method='predict_proba', grid=[.75, .25])
        self.assertEqual(result['selected_configuration']['fusion_weight'], .75)
        self.assertTrue(all(method == 'predict_proba' and len(X) == 1 for method, X in self.predicted))
        self.assertEqual(len(scored), 4)

    def test_invalid_grid_is_validated_before_any_fit(self):
        for function, grid in [(tune_mixed_weights, []), (tune_mixed_weights, [(1, 1)]),
                               (tune_mixed_weights, [(1, 1, 1), (-1, 1, 1)]),
                               (tune_fusion_weights, [.5, float('nan')]),
                               (tune_fusion_weights, [])]:
            with self.subTest(function=function, grid=grid), self.assertRaises(ValueError):
                self.run_tuning(function, grid=grid)
            self.assertEqual(self.created, [])
        for function, options in [(tune_mixed_weights, {'numeric_weight': 4}),
                                  (tune_fusion_weights, {'fusion_weight': .1})]:
            with self.assertRaises(ValueError):
                self.run_tuning(function, policy_options=options)

    def test_failures_and_reused_predictors_are_not_dropped(self):
        def failing(policy):
            if policy.numeric_weight == 2:
                raise RuntimeError('declared candidate failed')
            return self.factory(policy)
        with self.assertRaisesRegex(RuntimeError, 'declared candidate failed'):
            tune_mixed_weights(self.X, self.y, n_neighbors=1, predictor_factory=failing,
                               folds=self.folds, score=lambda y, p: 1.)
        same = self.factory(type('Policy', (), {'numeric_weight': 1})())
        with self.assertRaisesRegex(ValueError, 'fresh predictors'):
            tune_mixed_weights(self.X, self.y, n_neighbors=1, predictor_factory=lambda policy: same,
                               folds=self.folds, score=lambda y, p: 1.)

    def test_non_iid_requires_and_preserves_declared_metadata(self):
        with self.assertRaisesRegex(ValueError, 'group identities'):
            self.run_tuning(regime='grouped')
        with self.assertRaisesRegex(ValueError, 'timestamps'):
            self.run_tuning(regime='temporal')
        self.assertEqual(self.created, [])
        groups = np.repeat(np.arange(4), 2)
        result = self.run_tuning(regime='grouped', groups=groups)
        self.assertEqual(result['regime'], 'grouped')
        self.assertEqual(result['folds'][0], {'train': [0, 1], 'validation': [2, 3]})
        result = self.run_tuning(regime='temporal', times=np.arange(8))
        self.assertEqual(result['regime'], 'temporal')
        with self.assertRaisesRegex(ValueError, 'group boundaries'):
            self.run_tuning(regime='grouped', groups=np.ones(8))
        with self.assertRaisesRegex(ValueError, 'follow training strictly'):
            self.run_tuning(regime='temporal', times=-np.arange(8))

    def test_invalid_scores_and_row_identity_are_not_silent(self):
        with self.assertRaisesRegex(ValueError, 'aligned row identities'):
            tune_mixed_weights(self.X, self.y.reset_index(drop=True), n_neighbors=1,
                               predictor_factory=self.factory, folds=self.folds, score=lambda y, p: 1.)
        with self.assertRaisesRegex(ValueError, 'Invalid inner-validation error'):
            tune_mixed_weights(self.X, self.y, n_neighbors=1, predictor_factory=self.factory,
                               folds=self.folds, score=lambda y, p: np.nan)


if __name__ == '__main__':
    unittest.main()
