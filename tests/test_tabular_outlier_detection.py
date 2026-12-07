"""Contract checks for label-free residual scoring through the public API."""
import unittest

import numpy as np
import pandas as pd

from tfm_toolkit.tools.decision.tabular_outlier_detection import ResidualOutlierDetector
from tfm_toolkit.tools.decision.tabular_outlier_detection.example import LeastSquares


class ResidualTests(unittest.TestCase):
    def setUp(self):
        self.train = pd.DataFrame({"a": np.arange(20.), "b": 2*np.arange(20.)})
        self.query = pd.DataFrame({"a": [21., 21.], "b": [42., -42.]}, index=[7, 7])

    def test_held_out_dependency_break_and_order(self):
        detector = ResidualOutlierDetector(LeastSquares).fit(self.train)
        result = detector.score_samples(self.query)
        self.assertTrue(result.index.equals(self.query.index))
        self.assertLess(result.iloc[0], 1e-10)
        self.assertGreater(result.iloc[1], 1)
        alone = detector.score_samples(self.query.iloc[:1])
        np.testing.assert_allclose(result.iloc[:1], alone)

    def test_reuse_matches_reprepare_and_counts(self):
        calls = []
        class Recording(LeastSquares):
            def prepare(inner, X, y):
                self.assertNotIn(y.name, X.columns)
                self.assertEqual(len(X), len(self.train))
                calls.append((X.copy(), y.copy()))
                return super().prepare(X, y)
        warm = ResidualOutlierDetector(Recording).fit(self.train)
        self.assertEqual(len(calls), 2)
        expected = warm.score_samples(self.query)
        warm.score_samples(self.query)
        self.assertEqual(len(calls), 2)
        cold = ResidualOutlierDetector(Recording, reuse=False).fit(self.train)
        np.testing.assert_allclose(cold.score_samples(self.query), expected)
        cold.score_samples(self.query)
        self.assertEqual(len(calls), 6)

    def test_no_labels_and_copies(self):
        detector = ResidualOutlierDetector(LeastSquares).fit(self.train)
        expected = detector.score_samples(self.query)
        self.train.iloc[:, :] = 999
        np.testing.assert_allclose(detector.score_samples(self.query), expected)
        with self.assertRaises(TypeError):
            detector.fit(self.train, pd.Series([0]*len(self.train)))

    def test_train_only_imputation_reordered_columns(self):
        detector = ResidualOutlierDetector(LeastSquares).fit(self.train)
        query = self.query.copy()
        query.iloc[0, 0] = np.nan
        expected = detector.score_samples(query.fillna(self.train.median()))
        np.testing.assert_allclose(detector.score_samples(query[["b", "a"]]), expected)

    def test_failures_and_failed_refit(self):
        detector = ResidualOutlierDetector(LeastSquares)
        with self.assertRaises(ValueError):
            detector.score_samples(self.query)
        for bad in (self.train.iloc[:0], self.train[["a"]], self.train.assign(a=np.inf),
                    self.train.assign(a=np.nan), self.train.assign(a="category")):
            with self.assertRaises(ValueError):
                detector.fit(bad)
        detector.fit(self.train)
        with self.assertRaises(ValueError):
            detector.score_samples(self.query.rename(columns={"a":"c"}))
        with self.assertRaises(ValueError):
            detector.fit(self.train.iloc[:0])
        with self.assertRaises(ValueError):
            detector.score_samples(self.query)

    def test_constants_empty_and_target_budget(self):
        detector = ResidualOutlierDetector(LeastSquares).fit(self.train.assign(c=3.))
        self.assertEqual(len(detector.score_samples(self.query.assign(c=3.).iloc[:0])), 0)
        self.assertGreater(detector.score_samples(self.query.assign(c=30.)).iloc[0], 1)
        a = ResidualOutlierDetector(LeastSquares, max_targets=1, seed=3).fit(self.train)
        b = ResidualOutlierDetector(LeastSquares, max_targets=1, seed=3).fit(self.train)
        self.assertEqual(a.targets_, b.targets_)
        self.assertEqual(len(a.targets_), 1)


class BenchmarkTests(unittest.TestCase):
    def test_manifest_and_missing_coverage_are_not_success(self):
        import json
        from tfm_toolkit.tools.decision.tabular_outlier_detection.benchmark import MANIFEST
        from tfm_toolkit.tools.decision.tabular_outlier_detection.report import summarize
        manifest = json.loads(MANIFEST.read_text())
        self.assertEqual(len(manifest['files']), 121)
        self.assertEqual(len({e['source'] for e in manifest['files']}), 57)
        self.assertEqual(sum(len(e['seeds']) for e in manifest['files']), 215)
        report = summarize([])
        self.assertFalse(report['success_criterion_met'])
        for arm in report['arms'].values():
            self.assertEqual(len(arm['datasets']), 57)
            self.assertEqual(arm['summaries']['classical']['expected_sources'], 47)
            self.assertEqual(arm['summaries']['embedding']['expected_sources'], 10)
            self.assertIsNone(arm['summaries']['full']['metrics'])

    def test_review_budget_ceil_and_tie_rule(self):
        from tfm_toolkit.tools.decision.tabular_outlier_detection.benchmark import metrics
        y = np.zeros(101, dtype=int)
        y[0] = 1
        # Two reviews, stable order decides tied scores; AP still threshold-based.
        result = metrics(y, np.ones(101))
        self.assertEqual(result['review_rows'], 2)
        self.assertEqual(result['precision_at_1pct'], .5)
        self.assertAlmostEqual(result['ap'], 1/101)

    def test_final_partial_batch_and_scoring_time_transforms(self):
        from tfm_toolkit.tools.decision.tabular_outlier_detection.benchmark import evaluate, QueryTransform
        observed=[]
        class Scorer:
            def fit(self, train):
                return self
            def score_samples(self, query):
                observed.append(query.copy())
                return query.iloc[:,0].to_numpy()
        query = pd.DataFrame({'a':np.arange(257.)})
        scorer = QueryTransform(Scorer(), {'query_scale':[2.], 'query_offset':[1.]})
        result, scores = evaluate(scorer, query, query, (np.arange(257)>250).astype(int),
                                  seed=1, repeats=2)
        self.assertEqual([len(q) for q in observed], [256,256,1,256,1])
        np.testing.assert_array_equal(scores, np.arange(257.)*2+1)
        self.assertEqual(result['scored_rows'], 257)


class SuiteTests(unittest.TestCase):
    def test_complete_schedule_not_per_file_macro(self):
        from tfm_toolkit.tools.decision.tabular_outlier_detection.run_suite import plan
        rows = plan(['pyod-knn','pyod-iforest'])
        self.assertEqual(len(rows),430)
        for route in ('pyod-knn','pyod-iforest'):
            subset=[r for r in rows if r['route']==route]
            self.assertEqual(len({r['source'] for r in subset}),57)
            self.assertEqual(sum(r['suite']=='classical' for r in subset),141)
            self.assertEqual(len({(r['dataset_path'],r['seed']) for r in subset}),215)

    def test_process_timeout_is_observed_and_reaped(self):
        from pathlib import Path
        import sys
        import tempfile
        from tfm_toolkit.tools.decision.tabular_outlier_detection.run_suite import run_bounded
        with tempfile.TemporaryDirectory() as folder:
            code, timed_out=run_bounded([sys.executable,'-c','import time; time.sleep(5)'],
                                       Path(folder)/'child.log',.05)
        self.assertTrue(timed_out)
        self.assertNotEqual(code,0)


class OptionalBackendTests(unittest.TestCase):
    def test_kumo_prepared_targets_own_seeded_models(self):
        from contextlib import nullcontext
        import sys
        import types
        from unittest.mock import patch
        from tfm_toolkit.backends import KumoTabular
        generators,models=[],[]
        class Generator:
            def __init__(self,device):
                self.device=device
                generators.append(self)
            def manual_seed(self,seed):
                self.seed=seed
                return self
        class Tensor:
            def __init__(self,values):
                self.values=values
            def detach(self):return self
            def cpu(self):return self
            def numpy(self):return self.values
        class Table:
            @staticmethod
            def from_pandas(frame,**kwargs):return frame
        class Model:
            def __init__(self,**kwargs):models.append(self)
            def eval(self):return self
            def fit(self,x,y,generator):
                self.mean=float(y.iloc[:,0].mean())
                self.generator=generator
            def predict(self,x):
                return {'q500':types.SimpleNamespace(numerical=Tensor(np.full(len(x),self.mean)))}
        modules={'torch':types.SimpleNamespace(Generator=Generator,inference_mode=nullcontext),
                 'sdm':types.SimpleNamespace(TableTensor=Table),
                 'sdm.models':types.SimpleNamespace(KumoTabular=Model)}
        with patch.dict(sys.modules,modules):
            backend=KumoTabular(device='cpu',seed=17)
            X=pd.DataFrame({'a':[1.,2.,3.]})
            first=backend.prepare(X,pd.Series([1.,2.,3.]))
            second=backend.prepare(X,pd.Series([5.,6.,7.]))
            np.testing.assert_array_equal(first(X),[2.,2.,2.])
            np.testing.assert_array_equal(second(X),[6.,6.,6.])
        self.assertEqual(len(models),2)
        self.assertIsNot(generators[0],generators[1])
        self.assertEqual([(g.device,g.seed) for g in generators],[('cpu',17),('cpu',17)])


class CheckpointContractTests(unittest.TestCase):
    def test_wrong_tabpfn_weights_fail_before_optional_model_import(self):
        import io
        import json
        from contextlib import redirect_stdout
        from pathlib import Path
        import sys
        import tempfile
        from unittest.mock import patch
        from tfm_toolkit.tools.decision.tabular_outlier_detection.benchmark import main
        with tempfile.TemporaryDirectory() as folder:
            checkpoint=Path(folder)/'wrong-weights'
            checkpoint.write_text('not the pinned standard TabPFN 3.5 checkpoint')
            output=Path(folder)/'outcome.json'
            arguments=['benchmark','--synthetic','--route','tabpfn-residual',
                       '--checkpoint',str(checkpoint),'--output',str(output)]
            with patch.object(sys,'argv',arguments), redirect_stdout(io.StringIO()):
                with self.assertRaises(SystemExit):main()
            record=json.loads(output.read_text())
        self.assertEqual(record['status'],'failed')
        self.assertEqual(record['source'],'synthetic')
        self.assertIn('pinned standard TabPFN 3.5 checkpoint',record['error'])


if __name__ == '__main__':
    unittest.main()
