"""Opt-in official source-ID ties, without model fits or downloads."""

import sys
import types
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from tfm_toolkit.tools.context.per_query_context_selection.bank import ContextBank
from tfm_toolkit.tools.context.per_query_context_selection.selectors import HybridContext, LeafContext, MixedFeatureContext


class FakeLeafModel:
    def __init__(self, **options):
        pass
    def fit(self, X, y, **options):
        pass
    def calc_leaf_indexes(self, X):
        return np.zeros((len(X), 2), dtype=int)


class RowIdTests(unittest.TestCase):
    def setUp(self):
        self.X = pd.DataFrame({'x': [0., 0., 0., 0.]}, index=[40, 20, 30, 10])
        self.y = pd.Series([0, 0, 1, 1], index=self.X.index)
        self.Q = pd.DataFrame({'x': [0., 0.]}, index=[9, 9])
        self.catboost = types.SimpleNamespace(CatBoostClassifier=FakeLeafModel,
                                              CatBoostRegressor=FakeLeafModel)

    def test_mixed_ties_original_ids_inner_subsets_and_snapshot(self):
        policy = MixedFeatureContext(2, tie_by_index=True)
        self.assertEqual(list(policy.prepare(self.X, self.y)(self.Q)), [(1, 3)] * 2)
        self.assertEqual(next(policy.prepare_ranker(self.X, self.y)(self.Q)).tolist(), [3, 1, 2, 0])
        subset = self.X.iloc[[2, 0, 1]]
        self.assertEqual(next(MixedFeatureContext(1, tie_by_index=True).prepare(subset, self.y.iloc[[2, 0, 1]])(self.Q)), (2,))
        rank = policy.prepare_ranker(self.X, self.y)
        self.X.index = [0, 1, 2, 3]
        self.assertEqual(next(rank(self.Q)).tolist(), [3, 1, 2, 0])
        # Returned contexts remain positions in the supplied training frame.
        self.assertEqual(next(MixedFeatureContext(2).prepare(self.X, self.y)(self.Q)), (0, 1))

    def test_leaf_ties_and_hybrid_child_flags(self):
        with patch.dict(sys.modules, catboost=self.catboost), patch('importlib.metadata.version', return_value='1.2.10'):
            leaf = LeafContext(2, tie_by_index=True)
            self.assertEqual(next(leaf.prepare_ranker(self.X, self.y)(self.Q)).tolist(), [3, 1, 2, 0])
            self.assertEqual(next(leaf.prepare(self.X, self.y)(self.Q)), (1, 3))
            hybrid = HybridContext(2, tie_by_index=True)
            self.assertTrue(hybrid.mixed.tie_by_index)
            self.assertTrue(hybrid.leaf.tie_by_index)
            self.assertEqual(list(hybrid.prepare(self.X, self.y)(self.Q)), [(1, 3)] * 2)

    def test_final_hybrid_score_ties_use_source_ids(self):
        for enabled, expected in [(False, (0,)), (True, (3,))]:
            policy = HybridContext(1, tie_by_index=enabled)
            with patch.object(policy.mixed, 'prepare_ranker', return_value=lambda q: (np.arange(4) for _ in range(len(q)))), patch.object(policy.leaf, 'prepare_ranker', return_value=lambda q: (np.arange(4)[::-1] for _ in range(len(q)))):
                selected = policy.prepare(self.X, self.y)
                self.assertEqual(list(selected(self.Q)), [expected] * 2)
                self.assertEqual(list(selected(self.Q.iloc[::-1])), [expected] * 2)

    def test_class_coverage_chooses_best_id_per_class(self):
        self.assertEqual(next(MixedFeatureContext(2, classification=True, tie_by_index=True).prepare(self.X, self.y)(self.Q)), (1, 3))
        self.assertEqual(next(MixedFeatureContext(2, classification=True).prepare(self.X, self.y)(self.Q)), (0, 2))

    def test_invalid_source_ids_rejected_before_full_pool_or_model_fit(self):
        for ids in [[1, 1, 2, 3], [-1, 0, 2, 3], ['a', 'b', 'c', 'd'],
                    [0., 1., 2., 3.], [False, True, False, True], [0, 1, 2, None]]:
            X = self.X.set_axis(ids)
            y = self.y.set_axis(ids)
            for kind in [MixedFeatureContext, LeafContext, HybridContext]:
                for cap in [1, 4]:
                    with self.subTest(ids=ids, kind=kind, cap=cap), self.assertRaisesRegex(ValueError, 'source row IDs'):
                        kind(cap, tie_by_index=True).prepare(X, y)
                    if kind is not LeafContext:
                        with self.assertRaisesRegex(ValueError, 'source row IDs'):
                            ContextBank(kind(cap, tie_by_index=True)).prepare(X, y)
            for kind in [MixedFeatureContext, LeafContext]:
                with self.assertRaisesRegex(ValueError, 'source row IDs'):
                    kind(1, tie_by_index=True).prepare_ranker(X, y)

    def test_generic_duplicate_and_noninteger_indices_still_supported(self):
        for ids in [[7, 7, 8, 8], ['d', 'b', 'c', 'a']]:
            X, y = self.X.set_axis(ids), self.y.set_axis(ids)
            with patch.dict(sys.modules, catboost=self.catboost), patch('importlib.metadata.version', return_value='1.2.10'):
                for kind in [MixedFeatureContext, LeafContext, HybridContext]:
                    self.assertEqual(next(kind(1).prepare(X, y)(self.Q)), (0,))
                    self.assertEqual(next(kind(4).prepare(X, y)(self.Q)), (0, 1, 2, 3))

    def test_uint64_ids_are_not_coerced_to_lossy_float(self):
        X = self.X.set_axis(pd.Index([2**63 + 4, 2**63 + 2, 2**63 + 3, 2**63 + 1], dtype='uint64'))
        y = self.y.set_axis(X.index)
        self.assertEqual(next(MixedFeatureContext(1, tie_by_index=True).prepare(X, y)(self.Q)), (3,))

    def test_bank_inherits_source_tie_break_for_hybrid_anchor_routing(self):
        for kind in [MixedFeatureContext, HybridContext]:
            for enabled, expected in [(False, (0,)), (True, (3,))]:
                base = kind(1, tie_by_index=enabled)
                # Distinct anchor contexts isolate routing, rather than letting
                # identical tied local contexts hide the chosen anchor.
                with patch.object(base, 'prepare', return_value=lambda q: ((i,) for i in range(len(q)))):
                    bank = ContextBank(base, bank_size=4)
                    select = bank.prepare(self.X, self.y)
                self.assertEqual(bank.routing_options['tie_by_index'], enabled)
                self.assertEqual(list(select(self.Q)), [expected] * 2)


if __name__ == '__main__':
    unittest.main()
