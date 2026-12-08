import unittest
import json
import tempfile
import hashlib
import sys
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd

from tfm_toolkit import Predictor
from tfm_toolkit.tools.context.per_query_context_selection.example import ContextMean
from tfm_toolkit.tools.decision.regression_prediction_intervals import RegressionIntervals, conformal_radius
from tfm_toolkit.tools.decision.regression_prediction_intervals.protocol import calibration_partition, verify_partition_provenance


class IntervalTests(unittest.TestCase):
    def setUp(self):
        self.X = pd.DataFrame({"x": np.arange(100)}, index=np.arange(100))
        self.y = pd.Series(np.arange(100), index=self.X.index, dtype=float)
        proper = pd.DataFrame({"x":np.arange(-10,0)}, index=np.arange(-10,0))
        self.predictor = Predictor(backend=ContextMean()).fit(proper, pd.Series(np.arange(10),index=proper.index))

    def test_order_statistic_and_insufficient_support(self):
        self.assertEqual(conformal_radius(np.arange(1, 10)), 9)
        self.assertEqual(conformal_radius(np.arange(1, 101)), 91)
        for values in ([], np.arange(8), [np.nan] * 10):
            with self.assertRaises(ValueError):
                conformal_radius(values)

    def test_point_intervals_preserve_order_and_duplicate_indices(self):
        with patch.object(self.predictor,"fit",side_effect=AssertionError("Calibration must not refit")):
            tool = RegressionIntervals(self.predictor).calibrate(self.X, self.y)
        query = self.X.iloc[[8, 2, 8]]
        result = tool.predict(query)
        self.assertEqual(result.index.tolist(), [8, 2, 8])
        self.assertEqual(result.lower.tolist(), [-81.0] * 3)
        self.assertEqual(result.upper.tolist(), [90.0] * 3)

    def test_invalid_inputs_and_missing_calibration(self):
        tool = RegressionIntervals(self.predictor)
        with self.assertRaisesRegex(ValueError, "calibrate"):
            tool.predict(self.X)
        with self.assertRaisesRegex(ValueError, "aligned"):
            tool.calibrate(self.X, self.y.iloc[::-1])
        for coverage in (0, 1, True, np.nan):
            with self.assertRaises(ValueError):
                RegressionIntervals(self.predictor, coverage=coverage)

    def test_cqr_negative_correction_and_crossing_rejection(self):
        def bands(X):
            return pd.DataFrame({"lower": -np.ones(len(X)), "upper": np.ones(len(X))}, index=X.index)
        tool = RegressionIntervals(self.predictor, quantiles=bands).calibrate(self.X, self.y * 0)
        result = tool.predict(self.X)
        np.testing.assert_array_equal(result.to_numpy(), np.zeros((100, 2)))
        with self.assertRaisesRegex(ValueError, "cross"):
            RegressionIntervals(self.predictor, quantiles=lambda X: bands(X).rename(columns={"lower": "upper", "upper": "lower"})[["lower", "upper"]]).calibrate(self.X, self.y)

    def test_fixture_coverage_on_exchangeable_gaussian_rows(self):
        rng = np.random.default_rng(9841)
        X = pd.DataFrame({"x": np.zeros(3000)})
        y = pd.Series(rng.normal(size=3000))
        tool = RegressionIntervals(self.predictor).calibrate(X.iloc[:1000], y.iloc[:1000])
        bands = tool.predict(X.iloc[1000:])
        covered = (y.iloc[1000:] >= bands.lower) & (y.iloc[1000:] <= bands.upper)
        self.assertTrue(0.87 <= covered.mean() <= 0.93)

    def test_partition_constraints(self):
        for regime in ("iid", "group", "temporal", "group_time"):
            groups = np.repeat(np.arange(20), 25)
            times = np.arange(500)
            proper, cal = calibration_partition(500, regime=regime, groups=groups, timestamps=times)
            self.assertGreaterEqual(len(cal), 50)
            self.assertFalse(set(proper) & set(cal))
            self.assertEqual(len(proper) + len(cal), 500)
            if regime in ("group", "group_time"):
                self.assertFalse(set(groups[proper]) & set(groups[cal]))
                self.assertGreaterEqual(len(set(groups[cal])), 2)
            if regime in ("temporal", "group_time"):
                self.assertLess(times[proper].max(), times[cal].min())
        with self.assertRaisesRegex(ValueError, "Ineligible"):
            calibration_partition(100)
        with self.assertRaisesRegex(ValueError, "chronological"):
            calibration_partition(500, regime="group_time", groups=np.tile(np.arange(20),25), timestamps=np.arange(500))

    def test_mapie_parity_on_identical_saved_outputs(self):
        try:
            import mapie
        except ImportError:
            self.skipTest("Install MAPIE 1.6.0 for baseline contract tests.")
        from tfm_toolkit.tools.decision.regression_prediction_intervals.benchmark import evaluate
        rng = np.random.default_rng(42)
        frame = pd.DataFrame({"partition": ["proper_train"]*100+["calibration"]*100+["test"]*100,
                              "y": rng.normal(size=300), "prediction": np.zeros(300),
                              "lower": np.full(300,-1.5), "upper": np.full(300,1.5)})
        results = evaluate(frame)["results"]
        for route in ("point", "cqr"):
            self.assertEqual(results[route]["max_absolute_bound_delta"], 0)

    def test_local_scale_uses_normalized_scores_and_rejects_zero(self):
        X = pd.DataFrame({"scale": np.tile([1.,10.],50)})
        class Zero:
            def predict(self, rows):
                return pd.Series(0., index=rows.index)
        tool = RegressionIntervals(Zero(), scale=lambda rows: rows.scale)
        tool.calibrate(X, X.scale)
        bands = tool.predict(X)
        np.testing.assert_array_equal(bands.upper, X.scale)
        np.testing.assert_array_equal(bands.lower, -X.scale)
        with self.assertRaisesRegex(ValueError, "positive"):
            RegressionIntervals(Zero(), scale=lambda rows: rows.scale*0).calibrate(X, X.scale)

    def test_scaled_fixture_coverage_with_heterogeneous_noise(self):
        rng = np.random.default_rng(123)
        X = pd.DataFrame({"scale": np.tile([1.,5.], 1500)})
        y = pd.Series(rng.normal(size=3000) * X.scale)
        class Zero:
            def predict(self, rows):
                return pd.Series(0., index=rows.index)
        tool = RegressionIntervals(Zero(), scale=lambda rows: rows.scale)
        tool.calibrate(X.iloc[:1000], y.iloc[:1000])
        bands = tool.predict(X.iloc[1000:])
        for scale in (1.,5.):
            rows = X.iloc[1000:].scale == scale
            covered = (y.iloc[1000:][rows] >= bands.lower[rows]) & (y.iloc[1000:][rows] <= bands.upper[rows])
            self.assertTrue(.87 <= covered.mean() <= .93)

    def test_native_width_cqr_reuses_one_inference_per_request(self):
        calls = []
        def bands(X):
            calls.append(len(X))
            return pd.DataFrame({"lower": -X.x-1., "upper": X.x+1.}, index=X.index)
        tool = RegressionIntervals(self.predictor, quantiles=bands, scale="native_width")
        tool.calibrate(self.X, self.y)
        tool.predict(self.X.iloc[:3])
        self.assertEqual(calls, [100,3])
        with self.assertRaisesRegex(ValueError, "native quantile"):
            RegressionIntervals(self.predictor, scale="native_width")

    def test_cohort_weights_datasets_equally_and_keeps_unrun_attempts(self):
        try:
            import mapie
        except ImportError:
            self.skipTest("Install MAPIE 1.6.0 for cohort replay tests.")
        from tfm_toolkit.tools.decision.regression_prediction_intervals.cohort import evaluate_cohort
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runs = []
            for i, (dataset, radius) in enumerate((("a",.5),("a",1.5),("b",5.))):
                frame = pd.DataFrame({"partition":["proper_train"]*10+["calibration"]*50+["test"]*10,
                                      "y":[0.]*10+[radius]*50+[0.]*10, "prediction":0.})
                frame.to_csv(root/f"{i}.csv",index=False)
                (root/f"{i}.json").write_text(json.dumps({"seed":42}))
                runs.append(dict(backend="fixture",dataset=dataset,split_id=str(i),regime="iid",status="ready",predictions=f"{i}.csv",metadata=f"{i}.json"))
            runs.append(dict(backend="fixture",dataset="c",split_id="0",regime="iid",status="ineligible",reason="calibration support"))
            result = evaluate_cohort({"runs":runs},root)
            self.assertEqual(result["declared_attempts"],4)
            self.assertEqual(result["attempts"][-1]["status"],"ineligible")
            arm = next(r for r in result["aggregate_metrics"] if r["arm"]=="tool")
            self.assertEqual(arm["datasets"],2)
            self.assertEqual(arm["scaled_width"],6.)

    def test_cqr_arms_reject_crossing_independently(self):
        try:
            import mapie
        except ImportError:
            self.skipTest("Install MAPIE 1.6.0 for CQR comparator checks.")
        from tfm_toolkit.tools.decision.regression_prediction_intervals.benchmark import evaluate
        cases = [([0.]*90+[-9.]*10, 2.5, False, True),
                 ([0.]*91+[-9.]*5+[9.]*4, 8., True, False)]
        for labels, query_radius, symmetric_rejected, asymmetric_rejected in cases:
            frame = pd.DataFrame({"partition":["proper_train"]*10+["calibration"]*100+["test"]*10,
                                  "y":[0.]*10+labels+[0.]*10, "prediction":0.,
                                  "lower":[-10.]*110+[-query_radius]*10,
                                  "upper":[10.]*110+[query_radius]*10})
            result = evaluate(frame)["results"]["cqr"]
            self.assertEqual("rejected" in result["tool"],symmetric_rejected)
            self.assertEqual("rejected" in result["mapie_default_asymmetric"],asymmetric_rejected)

    def test_strict_provenance_reconstructs_official_order_and_calibration(self):
        official = np.random.default_rng(7).permutation(250)
        proper, cal = calibration_partition(250)
        test = np.arange(250,300)
        parts=[]
        for name,indices in (("proper_train",proper),("calibration",cal)):
            parts.append(pd.DataFrame({"partition":name,"row_position":official[indices],"train_ordinal":indices}))
        parts.append(pd.DataFrame({"partition":"test","row_position":test,"train_ordinal":-1}))
        frame=pd.concat(parts,ignore_index=True)
        digest=lambda rows:hashlib.sha256(np.asarray(rows,dtype='<i8').tobytes()).hexdigest()
        expected=dict(dataset="fixture",split_id="r0f0",regime="iid",train_rows=250,test_rows=50,official_train_sha256=digest(official),official_test_sha256=digest(test))
        metadata=dict(dataset="fixture",official_split="r0f0",seed=42,git_commit="fixture",config={"mode":"fixture"},versions={"fixture":"1"},checkpoint_revision="fixture",device="cpu",job_id="fixture",capture_sha256="fixture",row_hashes={name:digest(frame.loc[frame.partition==name,'row_position']) for name in ("proper_train","calibration","test")})
        self.assertEqual(verify_partition_provenance(frame,metadata,expected)["row_identity_and_policy"],"verified")
        bad=frame.copy();bad.loc[0,"train_ordinal"],bad.loc[1,"train_ordinal"]=bad.loc[1,"train_ordinal"],bad.loc[0,"train_ordinal"]
        with self.assertRaisesRegex(ValueError,"pinned split"):
            verify_partition_provenance(bad,metadata,expected)
        bad=frame.copy();bad.loc[0,"partition"]="calibration"
        metadata["row_hashes"]={name:digest(bad.loc[bad.partition==name,'row_position']) for name in ("proper_train","calibration","test")}
        with self.assertRaisesRegex(ValueError,"prespecified policy"):
            verify_partition_provenance(bad,metadata,expected)

    def test_capture_adapter_keeps_native_quantiles_on_the_same_fitted_model(self):
        from tfm_toolkit.tools.decision.regression_prediction_intervals.backends.causilo import CausiloCapture
        fitted=[];requested=[]
        class Regressor:
            def __init__(self,**options):pass
            def fit(self,X,y):fitted.append((X.copy(),y.copy()))
            def predict(self,X,**options):
                if options:
                    requested.append(options)
                    return np.tile([0.,1.,2.],(len(X),1))
                return np.ones(len(X))
        module=SimpleNamespace(CausiloRegressor=Regressor)
        with patch.dict(sys.modules,{"causilo":module}),patch("tfm_toolkit.tools.decision.regression_prediction_intervals.backends.causilo.version",return_value="1.5.1"):
            proper=self.X.iloc[:10].set_axis(np.arange(-10,0))
            prepared=CausiloCapture(proper,pd.Series(1.,index=proper.index),checkpoint="fixture")
            tool=RegressionIntervals(prepared,quantiles=prepared.quantiles).calibrate(self.X,self.y*0+1.)
            np.testing.assert_array_equal(tool.predict(self.X.iloc[:3]),np.ones((3,2)))
            self.assertEqual(len(fitted),1)
            self.assertTrue(all(r=={"output_type":"quantiles","quantiles":[.05,.5,.95]} for r in requested))

    def test_mapie_rank_parity_at_integer_and_fractional_finite_sample_levels(self):
        try:
            import mapie
        except ImportError:
            self.skipTest("Install MAPIE 1.6.0 for finite-rank parity.")
        from tfm_toolkit.tools.decision.regression_prediction_intervals.benchmark import evaluate
        for n in (50,59,69,99,100,138,139,199):
            rng=np.random.default_rng(n)
            frame=pd.DataFrame({"partition":["proper_train"]*100+["calibration"]*n+["test"]*20,
                                "y":rng.normal(size=120+n),"prediction":0.,"lower":-1.5,"upper":1.5})
            result=evaluate(frame)["results"]
            for route in ("point","cqr"):
                self.assertEqual(result[route]["max_absolute_bound_delta"],0.)

    def test_serving_rejection_does_not_suppress_other_routes(self):
        from tfm_toolkit.tools.decision.regression_prediction_intervals.capture import serving_measurements
        class Prepared:
            def predict(self,X):return pd.Series(0.,index=X.index)
            def quantiles(self,X):return pd.DataFrame({"lower":-X.width,"upper":X.width},index=X.index)
        calibration=pd.DataFrame({"width":[10.]*100})
        labels=pd.Series([0.]*91+[-9.]*9)
        query=pd.DataFrame({"width":[7.5]})
        torch=SimpleNamespace(cuda=SimpleNamespace(synchronize=lambda:None))
        with patch.dict(sys.modules,{"torch":torch}):
            result=serving_measurements(Prepared(),calibration,labels,query,{"latency_batches":[1],"warmup":1,"repeats":2},1.)
        self.assertIn("p95_ms",result["point/batch1"])
        self.assertIn("rejected",result["cqr/batch1"])
        self.assertIn("p95_ms",result["native_scaled_cqr/batch1"])


if __name__ == "__main__":
    unittest.main()
