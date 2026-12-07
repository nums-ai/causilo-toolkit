"""Finite context/cache contracts with tiny data and fake providers."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from tfm_toolkit import Predictor
from tfm_toolkit.tools.context.per_query_context_selection.bank import BankPredictor, ContextBank, PreparedBackendCache
from tfm_toolkit.tools.context.per_query_context_selection.selectors import FixedContext, HybridContext, MixedFeatureContext


class BankTests(unittest.TestCase):
    def setUp(self):
        self.X = pd.DataFrame({'x': [0., 1., 2., 3., 4., 5.], 'c': ['a', 'a', 'b', 'b', 'a', 'b']}, index=[4, 4, 8, 8, 9, 9])
        self.y = pd.Series([0, 0, 0, 1, 1, 1], index=self.X.index)
        self.Q = self.X.iloc[[0, 4, 2]].copy()

    def test_seeded_stratified_anchors_and_context_coverage(self):
        base = MixedFeatureContext(2, classification=True)
        bank = ContextBank(base, bank_size=3, seed=11)
        select = bank.prepare(self.X, self.y)
        expected = next(FixedContext(3, classification=True, seed=11).prepare(self.X, self.y)(self.X[:1]))
        self.assertEqual(bank.anchor_positions_, expected)
        self.assertEqual(len(bank.anchor_positions_), 3)
        self.assertLessEqual(len(bank.prepared_contexts_), 3)
        for rows in list(select(self.Q)) + list(bank.prepared_contexts_):
            self.assertEqual(len(rows), 2)
            self.assertEqual(set(self.y.iloc[list(rows)]), {0, 1})
        second = ContextBank(MixedFeatureContext(2, classification=True), bank_size=3, seed=11)
        self.assertEqual(list(select(self.Q)), list(second.prepare(self.X, self.y)(self.Q)))

    def test_peer_order_independence_snapshot_and_routing_tie(self):
        bank = ContextBank(MixedFeatureContext(2), bank_size=2, seed=2,
                           routing_options={'categorical_weight': 0})
        original_ranker = MixedFeatureContext.prepare_ranker
        routed_labels = []
        def spy_ranker(policy, X, y):
            routed_labels.append(y.copy())
            return original_ranker(policy, X, y)
        with patch.object(MixedFeatureContext, 'prepare_ranker', new=spy_ranker):
            select = bank.prepare(self.X, self.y)
        self.assertEqual(routed_labels[-1].tolist(), [0, 0])
        expected = list(select(self.Q))
        self.assertEqual(list(select(self.Q.iloc[::-1])), expected[::-1])
        self.assertEqual([next(select(self.Q.iloc[[i]])) for i in range(3)], expected)
        a, b = bank.anchor_positions_
        midpoint = pd.DataFrame({'x': [(self.X.x.iloc[a] + self.X.x.iloc[b]) / 2], 'c': ['unused']})
        base_select = bank.base_policy.prepare(self.X, self.y)
        self.assertEqual(next(select(midpoint)), next(base_select(self.X.iloc[[a]])))
        self.X.iloc[:, 0] = 999.
        self.assertEqual(list(select(self.Q)), expected)

    def test_prepare_once_and_deduplicate(self):
        base = MixedFeatureContext(2)
        with patch.object(base, 'prepare', return_value=lambda q: ((0, 1) for _ in range(len(q)))) as prepared:
            bank = ContextBank(base, bank_size=4)
            select = bank.prepare(self.X, self.y)
            list(select(self.Q))
            list(select(self.Q))
            prepared.assert_called_once()
            self.assertEqual(bank.prepared_contexts_, ((0, 1),))

    def test_full_pool_shortcut_has_no_tree_or_geometry_fit(self):
        base = HybridContext(6, classification=True)
        with patch.object(base, 'prepare', side_effect=AssertionError('base fit')), patch.object(MixedFeatureContext, 'prepare_ranker', side_effect=AssertionError('geometry')):
            bank = ContextBank(base, bank_size=1)
            self.assertEqual(list(bank.prepare(self.X, self.y)(self.Q)), [tuple(range(6))] * 3)
            self.assertEqual(bank.prepared_contexts_, (tuple(range(6)),))

    def test_invalid_budgets_eligibility_and_anchor_coverage(self):
        for size in [0, -1, True, 1.5]:
            with self.assertRaises(ValueError):
                ContextBank(MixedFeatureContext(2), bank_size=size)
        with self.assertRaisesRegex(ValueError, 'dynamic eligibility'):
            ContextBank(MixedFeatureContext(2, eligibility=lambda q: [True] * 6))
        small = ContextBank(MixedFeatureContext(2, classification=True), bank_size=1)
        self.assertEqual(len(list(small.prepare(self.X, self.y)(self.Q))), len(self.Q))
        self.assertEqual(len(small.anchor_positions_), 1)
        for rows in small.prepared_contexts_:
            self.assertEqual(set(self.y.iloc[list(rows)]), {0, 1})
        bank = ContextBank(MixedFeatureContext(2))
        bank.base_policy.eligibility = lambda q: [True] * 6
        with self.assertRaisesRegex(ValueError, 'dynamic eligibility'):
            bank.prepare(self.X, self.y)

    def test_global_zero_preserves_bank_and_small_fraction_rounds_down(self):
        defaults = ContextBank(MixedFeatureContext(2), bank_size=3, seed=11)
        expected = list(defaults.prepare(self.X, self.y)(self.Q))
        for fraction in [0, .1]:
            bank = ContextBank(MixedFeatureContext(2), bank_size=3, seed=11,
                               global_fraction=fraction)
            self.assertEqual(list(bank.prepare(self.X, self.y)(self.Q)), expected)
            self.assertEqual(bank.prepared_contexts_, defaults.prepared_contexts_)

    def test_global_fraction_reserves_seeded_rows_and_keeps_coverage(self):
        for fraction in [.25, .5, .75]:
            cap = 4
            count = int(np.floor(cap * fraction))
            bank = ContextBank(MixedFeatureContext(cap, classification=True),
                               bank_size=3, seed=11, global_fraction=fraction)
            select = bank.prepare(self.X, self.y)
            global_rows = next(FixedContext(count, seed=11,
                classification=count >= self.y.nunique()).prepare(self.X, self.y)(self.X[:1]))
            for context in bank.prepared_contexts_:
                self.assertEqual(len(context), cap)
                self.assertEqual(len(set(context)), cap)
                self.assertTrue(set(global_rows).issubset(context))
                self.assertEqual(set(self.y.iloc[list(context)]), {0, 1})
            expected = list(select(self.Q))
            self.assertEqual(list(select(self.Q.iloc[::-1])), expected[::-1])
            self.assertEqual([next(select(self.Q.iloc[[i]])) for i in range(3)], expected)

    def test_fraction_one_is_single_fixed_context_without_local_fit(self):
        for classification in [False, True]:
            base = HybridContext(3, classification=classification)
            bank = ContextBank(base, bank_size=3, seed=11, global_fraction=1)
            with patch.object(base, 'prepare', side_effect=AssertionError('local fit')):
                result = list(bank.prepare(self.X, self.y)(self.Q))
            fixed = next(FixedContext(3, classification=classification, seed=11).prepare(self.X, self.y)(self.X[:1]))
            self.assertEqual(bank.prepared_contexts_, (fixed,))
            self.assertEqual(result, [fixed] * len(self.Q))
        with self.assertRaisesRegex(ValueError, 'Class count'):
            ContextBank(MixedFeatureContext(1, classification=True), global_fraction=1).prepare(self.X, self.y)

    def test_global_overlap_deduplicates_and_seeded_fallback_fills(self):
        base = MixedFeatureContext(4)
        global_rows = next(FixedContext(2, seed=11).prepare(self.X, self.y)(self.X[:1]))
        with patch.object(base, 'prepare', return_value=lambda q: (global_rows for _ in range(len(q)))):
            bank = ContextBank(base, bank_size=3, seed=11, global_fraction=.5)
            bank.prepare(self.X, self.y)
        ranking = tuple(dict.fromkeys((*global_rows, *np.random.default_rng(11).permutation(6))))
        self.assertEqual(bank.prepared_contexts_, (tuple(sorted(ranking[:4])),))

    def test_fraction_validation(self):
        for fraction in [-1, 1.01, np.nan, np.inf, True, '0.5', [0.5]]:
            with self.subTest(fraction=fraction), self.assertRaisesRegex(ValueError, 'global_fraction'):
                ContextBank(MixedFeatureContext(2), global_fraction=fraction)



class CacheTests(unittest.TestCase):
    def setUp(self):
        self.X = pd.DataFrame({'x': [0., 1., 2.], 'c': ['a', 'b', 'a']}, index=[7, 7, 9])
        self.y = pd.Series([0, 1, 0], index=self.X.index)
        self.providers = []
        self.preparations = []

    def factory(self):
        owner = self
        class Backend:
            def prepare(self, X, y):
                owner.preparations.append(('predict', X.copy(), y.copy()))
                value = float(y.mean())
                return lambda q: pd.Series(value, index=q.index)
            def prepare_proba(self, X, y):
                owner.preparations.append(('predict_proba', X.copy(), y.copy()))
                return lambda q: pd.DataFrame({0: .6, 1: .4}, index=q.index)
        backend = Backend()
        self.providers.append(backend)
        return backend

    def test_full_fingerprint_duplicate_ids_and_mode_independence(self):
        cache = PreparedBackendCache(self.factory, max_contexts=8)
        callback = cache.prepare(self.X, self.y)
        self.assertIs(callback, cache.prepare(self.X.copy(), self.y.copy()))
        proba = cache.prepare_proba(self.X, self.y)
        self.assertIs(proba, cache.prepare_proba(self.X.copy(), self.y.copy()))
        self.assertEqual(cache.cache_count, 1)
        self.assertEqual(len(self.providers), 2)
        # Identical duplicate index identity does not conflate different rows.
        cache.prepare(self.X.iloc[[0]], self.y.iloc[[0]])
        cache.prepare(self.X.iloc[[1]], self.y.iloc[[1]])
        changed = self.X.copy()
        changed.iloc[0, 0] = 55
        cache.prepare(changed, self.y)
        labels = self.y.copy()
        labels.iloc[0] = 1
        cache.prepare(self.X, labels)
        cache.prepare(self.X.iloc[::-1], self.y.iloc[::-1])
        self.assertEqual(cache.cache_count, 6)
        self.assertEqual(list(callback(self.X)), [1 / 3] * 3)
        self.assertTrue(proba(self.X).index.equals(self.X.index))

    def test_schema_feature_order_index_and_label_name_in_fingerprint(self):
        cache = PreparedBackendCache(self.factory, max_contexts=8)
        cache.prepare(self.X, self.y)
        cache.prepare(self.X[['c', 'x']], self.y)
        cache.prepare(self.X.astype({'x': 'int64'}), self.y)
        renamed = self.X.rename_axis('source')
        cache.prepare(renamed, self.y.rename_axis('source'))
        cache.prepare(self.X, self.y.rename('target'))
        cache.prepare(self.X.set_axis([8, 8, 9]), self.y.set_axis([8, 8, 9]))
        self.assertEqual(cache.cache_count, 6)

    def test_prefill_deduplicates_and_prediction_reuses_resident_callbacks(self):
        bank = ContextBank(MixedFeatureContext(2), bank_size=3)
        select = bank.prepare(self.X, self.y)
        cache = PreparedBackendCache(self.factory, max_contexts=3)
        self.assertIs(cache.prefill(self.X, self.y, bank.prepared_contexts_), cache)
        setup_count = len(self.preparations)
        model = Predictor(backend=cache, context_policy=bank).fit(self.X, self.y)
        first = model.predict(self.X)
        second = model.predict(self.X.iloc[::-1])
        self.assertEqual(len(self.preparations), setup_count)
        self.assertEqual(list(second), list(first.iloc[::-1]))
        cache.prefill(self.X, self.y, bank.prepared_contexts_, prediction_method='predict_proba')
        self.assertEqual(cache.cache_count, len(bank.prepared_contexts_))
        self.assertEqual(len(self.preparations), 2 * setup_count)

    def test_bound_fails_without_eviction_and_fresh_fit_cache(self):
        cache = PreparedBackendCache(self.factory, max_contexts=1)
        old = cache.prepare(self.X, self.y)
        with self.assertRaisesRegex(ValueError, 'max_contexts'):
            cache.prepare(self.X.iloc[:1], self.y.iloc[:1])
        self.assertIs(cache.prepare(self.X, self.y), old)
        self.assertEqual(len(self.providers), 1)
        fresh = PreparedBackendCache(self.factory, max_contexts=1)
        self.assertIsNot(fresh.prepare(self.X, self.y), old)
        self.assertEqual(len(self.providers), 2)

    def test_invalid_factory_failure_alignment_and_method(self):
        same = self.factory()
        cache = PreparedBackendCache(lambda: same, max_contexts=2)
        cache.prepare(self.X, self.y)
        with self.assertRaisesRegex(ValueError, 'fresh independent'):
            cache.prepare_proba(self.X, self.y)
        with self.assertRaisesRegex(ValueError, 'aligned row identities'):
            cache.prepare(self.X, self.y.reset_index(drop=True))
        with self.assertRaisesRegex(ValueError, 'predict_proba'):
            cache.prefill(self.X, self.y, [], prediction_method='invalid')
        for value in [0, True, 1.2]:
            with self.assertRaises(ValueError):
                PreparedBackendCache(self.factory, max_contexts=value)
        broken = PreparedBackendCache(lambda: type('Bad', (), {'prepare': lambda self, X, y: None})())
        with self.assertRaisesRegex(ValueError, 'callback'):
            broken.prepare(self.X, self.y)
        self.assertEqual(broken.cache_count, 0)


class BankPredictorTests(unittest.TestCase):
    setUp = CacheTests.setUp
    factory = CacheTests.factory
    def test_point_eager_setup_repeated_requests_and_new_source_fit(self):
        bank = ContextBank(MixedFeatureContext(2), bank_size=2, seed=11)
        model = BankPredictor(backend_factory=self.factory, context_policy=bank)
        self.assertEqual(model.cache_count, 0)
        with self.assertRaisesRegex(ValueError, 'Call fit'):
            model.predict(self.X)
        self.assertIs(model.fit(self.X, self.y), model)
        count = len(self.preparations)
        old_cache = model._cache
        old_providers = list(self.providers)
        self.assertEqual(count, model.cache_count)
        result = model.predict(self.X)
        self.assertTrue(result.index.equals(self.X.index))
        self.assertEqual(list(model.predict(self.X.iloc[::-1])), list(result.iloc[::-1]))
        self.assertEqual(len(self.preparations), count)
        with self.assertRaisesRegex(ValueError, 'explicit classification classes'):
            model.predict_proba(self.X)
        changed = self.y.copy()
        changed.iloc[0] = 1
        model.fit(self.X, changed)
        self.assertIsNot(model._cache, old_cache)
        self.assertTrue(all(new is not old for new in self.providers[count:] for old in old_providers))
        self.assertGreater(len(self.preparations), count)
        second_count = len(self.preparations)
        model.predict(self.X)
        self.assertEqual(len(self.preparations), second_count)

    def test_probabilities_eager_setup_classes_and_query_identity(self):
        bank = ContextBank(MixedFeatureContext(2, classification=True), bank_size=2)
        model = BankPredictor(backend_factory=self.factory, context_policy=bank, classes=[1, 0])
        with self.assertRaisesRegex(ValueError, 'Call fit'):
            model.predict_proba(self.X)
        model.fit(self.X, self.y)
        count = len(self.preparations)
        self.assertTrue(all(mode == 'predict_proba' for mode, _, _ in self.preparations))
        proba = model.predict_proba(self.X)
        self.assertEqual(proba.columns.tolist(), [1, 0])
        self.assertTrue(proba.index.equals(self.X.index))
        pd.testing.assert_frame_equal(model.predict_proba(self.X.iloc[::-1]), proba.iloc[::-1])
        self.assertEqual(model.predict(self.X).tolist(), [0, 0, 0])
        self.assertEqual(len(self.preparations), count)
        self.assertEqual(model.cache_count, len(bank.prepared_contexts_))
        old_cache = model._cache
        model.fit(self.X, self.y)
        self.assertIsNot(model._cache, old_cache)
        self.assertEqual(len(self.preparations), 2 * count)

    def test_full_pool_and_failed_refit_discards_old_cache(self):
        model = BankPredictor(backend_factory=self.factory,
                              context_policy=ContextBank(MixedFeatureContext(3), bank_size=1))
        model.fit(self.X, self.y)
        self.assertEqual(model.cache_count, 1)
        model.predict(self.X)
        self.assertEqual(len(self.preparations), 1)
        with self.assertRaises(ValueError):
            model.fit(self.X, self.y.reset_index(drop=True))
        self.assertEqual(model.cache_count, 0)
        with self.assertRaisesRegex(ValueError, 'Call fit'):
            model.predict(self.X)
        with self.assertRaisesRegex(ValueError, 'ContextBank'):
            BankPredictor(backend_factory=self.factory, context_policy=MixedFeatureContext(2))
        with self.assertRaisesRegex(ValueError, 'classification'):
            BankPredictor(backend_factory=self.factory,
                          context_policy=ContextBank(MixedFeatureContext(2)), classes=[0, 1])
        proba = BankPredictor(backend_factory=self.factory,
                              context_policy=ContextBank(MixedFeatureContext(3, classification=True), bank_size=1),
                              classes=[0, 1]).fit(self.X, self.y)
        self.assertEqual(proba.cache_count, 1)
        self.assertTrue(proba.predict_proba(self.X).index.equals(self.X.index))


if __name__ == '__main__':
    unittest.main()
