"""Lightweight candidate contracts; no real CatBoost training or quality claims."""

import sys
import types
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from tfm_toolkit.tools.context.per_query_context_selection.selectors import (
    HybridContext, LeafContext, MixedFeatureContext, cover_classes,
)


class HybridTests(unittest.TestCase):
    def setUp(self):
        self.X = pd.DataFrame({'x': [0., 1., 2., 3.]})
        self.y = pd.Series(['a', 'a', 'a', 'b'])
        self.Q = pd.DataFrame({'x': [0., 3., 1.]}, index=[9, 9, 7])

    def fake_rankers(self, policy, mixed=(0, 1, 2, 3), leaf=(3, 2, 1, 0)):
        def factory(order):
            return lambda X, y: lambda queries: (np.array(order) for _ in range(len(queries)))
        return (patch.object(policy.mixed, 'prepare_ranker', side_effect=factory(mixed)),
                patch.object(policy.leaf, 'prepare_ranker', side_effect=factory(leaf)))

    def test_reciprocal_fusion_and_position_ties(self):
        policy = HybridContext(2)
        mixed, leaf = self.fake_rankers(policy)
        with mixed, leaf:
            # Opposite ranks have equal end scores; positions break ties.
            self.assertEqual(list(policy.prepare(self.X, self.y)(self.Q)), [(0, 3)] * 3)

    def test_coverage_uses_fused_best_representatives(self):
        policy = HybridContext(2, classification=True, fusion_weight=1)
        mixed, leaf = self.fake_rankers(policy)
        with mixed, leaf:
            self.assertEqual(list(policy.prepare(self.X, self.y)(self.Q)), [(0, 3)] * 3)

    def test_fusion_endpoints(self):
        for weight, expected in [(0, (2, 3)), (1, (0, 1))]:
            policy = HybridContext(2, fusion_weight=weight)
            mixed, leaf = self.fake_rankers(policy)
            with mixed, leaf:
                self.assertEqual(list(policy.prepare(self.X, self.y)(self.Q[:1])), [expected])

    def test_eligible_pool_and_no_fit_when_pool_fits(self):
        policy = HybridContext(2, classification=True,
                               eligibility=lambda q: np.array([True, False, False, True]))
        with patch.object(policy.mixed, 'prepare_ranker') as mixed, patch.object(policy.leaf, 'prepare_ranker') as leaf:
            self.assertEqual(list(policy.prepare(self.X, self.y)(self.Q)), [(0, 3)] * 3)
            mixed.assert_not_called()
            leaf.assert_not_called()
        with patch.object(LeafContext, 'prepare_ranker', side_effect=AssertionError('fit')):
            self.assertEqual(list(HybridContext(4).prepare(self.X, self.y)(self.Q)), [(0, 1, 2, 3)] * 3)

    def test_fusion_excludes_ineligible_rows_before_coverage(self):
        policy = HybridContext(2, classification=True,
                               eligibility=lambda q: np.array([False, True, True, True]))
        mixed, leaf = self.fake_rankers(policy, mixed=(1, 2, 3), leaf=(3, 2, 1))
        with mixed, leaf:
            self.assertEqual(list(policy.prepare(self.X, self.y)(self.Q)), [(1, 3)] * 3)

    def test_invalid_or_inconsistent_eligibility(self):
        for eligibility in [lambda q: [1, 0, 1, 0], lambda q: [False] * 4]:
            with self.assertRaises(ValueError):
                list(HybridContext(2, eligibility=eligibility).prepare(self.X, self.y)(self.Q))
        policy = HybridContext(1, eligibility=lambda q: np.array([True, True, False, True]))
        mixed, leaf = self.fake_rankers(policy, mixed=(0, 1, 3), leaf=(0, 2, 3))
        with mixed, leaf, self.assertRaisesRegex(ValueError, 'inconsistent eligible'):
            list(policy.prepare(self.X, self.y)(self.Q))

    def test_query_order_peer_independence_and_lazy_fresh_fits(self):
        policy = HybridContext(1)
        def leaf_factory(X, y):
            def rank(queries):
                for value in queries.x:
                    yield np.array([3, 2, 1, 0]) if value > 1 else np.array([0, 1, 2, 3])
            return rank
        with patch.object(policy.leaf, 'prepare_ranker', side_effect=leaf_factory) as fit:
            first = policy.prepare(self.X, self.y)
            batch = list(first(self.Q))
            self.assertEqual(batch, [next(first(self.Q.iloc[[i]])) for i in range(3)])
            self.assertEqual(list(first(self.Q.iloc[::-1])), batch[::-1])
            self.assertEqual(fit.call_count, 1)
            # Each prepare owns separate training state even on the same policy.
            list(policy.prepare(self.X, self.y)(self.Q[:1]))
            self.assertEqual(fit.call_count, 2)

    def test_lazy_fit_snapshots_training(self):
        policy = HybridContext(1, eligibility=lambda q: np.array([True, False, False, False])
                               if q.x == 0 else np.ones(4, dtype=bool))
        with patch.object(policy.leaf, 'prepare_ranker', return_value=lambda q: iter([np.arange(4)])) as fit:
            prepared = policy.prepare(self.X, self.y)
            list(prepared(self.Q[:1]))
            fit.assert_not_called()
            self.X.iloc[0, 0] = 999
            self.y.iloc[0] = 'changed'
            list(prepared(self.Q.iloc[[1]]))
            self.assertEqual(fit.call_args.args[0].iloc[0, 0], 0)
            self.assertEqual(fit.call_args.args[1].iloc[0], 'a')

    def test_invalid_weight_and_impossible_coverage(self):
        for weight in [-1, 2, np.nan, np.inf, True, '0.5', [0.5]]:
            with self.assertRaises(ValueError):
                HybridContext(1, fusion_weight=weight)
        policy = HybridContext(1, classification=True)
        mixed, leaf = self.fake_rankers(policy)
        with mixed, leaf, self.assertRaisesRegex(ValueError, 'Class count'):
            list(policy.prepare(self.X, self.y)(self.Q))

    def test_mixed_ranker_keeps_baseline_selection_and_training_snapshot(self):
        X = pd.DataFrame({'x': [0., 0., 3., 8.], 'c': ['x', 'x', 'y', None]})
        Q = pd.DataFrame({'x': [0., 9.], 'c': ['x', None]})
        policy = MixedFeatureContext(2, classification=True)
        rank = policy.prepare_ranker(X, self.y)
        selected = list(policy.prepare(X, self.y)(Q))
        self.assertEqual(selected, [cover_classes(r, self.y, 2, True) for r in rank(Q)])
        self.assertEqual(list(rank(Q))[0].tolist(), [0, 1, 2, 3])
        X.iloc[0, 0] = 999
        self.assertEqual(list(rank(Q))[0].tolist(), [0, 1, 2, 3])

    def test_leaf_ranker_fits_once_per_prepare_and_only_training(self):
        fits = []
        class FakeModel:
            def __init__(self, **options):
                self.options = options
            def fit(self, X, y, **kwargs):
                fits.append((X.copy(), y.copy(), self.options))
            def calc_leaf_indexes(self, X):
                return (X[['x']].to_numpy() > 1).astype(int)
        module = types.SimpleNamespace(CatBoostClassifier=FakeModel, CatBoostRegressor=FakeModel)
        with patch.dict(sys.modules, catboost=module), patch('importlib.metadata.version', return_value='1.2.10'):
            policy = LeafContext(2, classification=True, seed=7, thread_count=1)
            rank = policy.prepare_ranker(self.X, self.y)
            self.assertEqual(list(rank(self.Q))[0].tolist(), [0, 1, 2, 3])
            list(rank(self.Q.iloc[::-1]))
            self.assertEqual(len(fits), 1)
            self.assertTrue(fits[0][0].equals(self.X))
            self.assertTrue(fits[0][1].equals(self.y))
            self.assertEqual(fits[0][2]['random_seed'], 7)
            selected = list(policy.prepare(self.X, self.y)(self.Q))
            self.assertEqual(selected, [cover_classes(r, self.y, 2, True) for r in rank(self.Q)])
            policy.prepare_ranker(self.X.iloc[:3], self.y.iloc[:3])
            self.assertEqual(len(fits), 3)
            self.assertEqual(len(fits[-1][0]), 3)


if __name__ == '__main__':
    unittest.main()
