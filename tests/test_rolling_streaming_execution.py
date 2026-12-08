"""One-scenario streaming primitives on three specifications/five windows."""

from dataclasses import replace
import gc
from pathlib import Path
import tempfile
import unittest
import weakref
from unittest.mock import patch

from tfm_toolkit.tools.evaluation.rolling_forecast_backtests import Forecast, ForecastSpec, Observation, Window
from tfm_toolkit.tools.evaluation.rolling_forecast_backtests.model_workload import forecast_id
from tfm_toolkit.tools.evaluation.rolling_forecast_backtests.streaming_execution import run_stream_arm
from tfm_toolkit.tools.evaluation.rolling_forecast_backtests.streaming_sink import (
    COMMIT_MARKER, CommittedForecastReader, iter_committed_rows,
)
from tfm_toolkit.tools.evaluation.rolling_forecast_backtests.window_manifest import SQLiteWindowManifest


def window(index):
    return Window.from_observations(configuration="tiny/D",series_id=str(index),target="target",origin=3,
        timestamps=(4,5),targets=(float(index+4),None),
        observations=[Observation(t,float(index+t),t) for t in range(4)])


def windows():
    return [window(index) for index in range(5)]


def prediction(offset):
    def fn(inputs):
        value=inputs.history[-1].value+offset
        return Forecast((value,value),((.1,(value-1,value-1)),(.5,(value,value)),(.9,(value+1,value+1))))
    return fn


def specs():
    return [(ForecastSpec("fixture:native","1","1",'{"setting":'+str(i)+'}'),prediction(i)) for i in range(3)]


def score(window,prediction):
    return {"error":sum(abs(actual-value) for actual,value in zip(window.targets,prediction.point) if actual is not None)}


class StreamingExecutionTests(unittest.TestCase):
    def setUp(self):
        self.temporary=tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root=Path(self.temporary.name)
        self.manifest_path=self.root/"manifest.sqlite"
        SQLiteWindowManifest.build(self.manifest_path,iter(windows()),{"revision":"tiny-1"}).close()

    def run_arm(self,arm,stage,forecasts=None,source=None,**kwargs):
        return run_stream_arm(source or (lambda:iter(windows())),self.manifest_path,forecasts or specs(),
            arm=arm,cache_root=self.root/(arm+"-cache"),output_dir=self.root/(arm+"-"+stage),
            scorer=kwargs.pop("scorer",score),**kwargs)

    def test_all_arms_source_orders_cold_warm_model_and_scorer_change(self):
        original=specs()
        changed=[(replace(original[0][0],implementation_revision="2"),prediction(100)),*original[1:]]
        baseline={}
        for arm in ("stock_fev","toolkit","artifact_cache"):
            source=(lambda:iter(windows())) if arm=="toolkit" else (lambda:reversed(windows()))
            for stage,current,scorer,expected in (
                ("cold",original,score,15),
                ("warm",original,score,15 if arm=="stock_fev" else 0),
                ("model",changed,score,15 if arm=="stock_fev" else 5),
                ("scorer",changed,lambda w,p:dict(error=score(w,p)["error"]*2,revision=2),15 if arm=="stock_fev" else 0)):
                with self.subTest(arm=arm,stage=stage):
                    report=self.run_arm(arm,stage,current,source,scorer=scorer)
                    self.assertEqual(report["counts"],dict(source_generated=15,selected=15,forecast_calls=expected,
                        cache_hits=0 if arm=="stock_fev" else 15-expected,completed=15,future_exposure_count=0))
                    self.assertEqual(report["output_manifest"]["counts"]["rows"],120)
                    logical=report["output_manifest"]["logical_digests"]
                    if stage in baseline:
                        self.assertEqual(logical,baseline[stage])
                    else:
                        baseline[stage]=logical
                    self.assertTrue((Path(report["output_dir"])/COMMIT_MARKER).exists())
        self.assertEqual(baseline["cold"],baseline["warm"])
        self.assertEqual(baseline["model"]["rows"],baseline["scorer"]["rows"])
        self.assertEqual(baseline["model"]["tensors"],baseline["scorer"]["tensors"])
        self.assertNotEqual(baseline["model"]["scores"],baseline["scorer"]["scores"])

    def test_fixed_prefix_membership_ignores_noncanonical_source_order(self):
        logical=None
        for arm in ("stock_fev","toolkit","artifact_cache"):
            events=[]
            report=self.run_arm(arm,"prefix",source=lambda:reversed(windows()),selection_end=6,
                                after_window=lambda event:events.append(event))
            self.assertEqual(report["counts"]["completed"],6)
            self.assertEqual(report["counts"]["source_generated"],10)
            self.assertEqual({event["combo_rank"] for event in events},set(range(6)))
            self.assertTrue(all("history" not in event for event in events))
            rows=list(iter_committed_rows(report["output_dir"]))
            self.assertEqual(len(rows),48)
            if logical is None:
                logical=report["output_manifest"]["logical_digests"]
            else:
                self.assertEqual(logical,report["output_manifest"]["logical_digests"])

    def test_callback_interruption_preserves_six_predictions_and_restart_reuses_them(self):
        for arm in ("toolkit","artifact_cache"):
            events=[]
            def interrupt(event):
                events.append(event)
                if event["completed"]==6:
                    raise InterruptedError("fixed40percent")
            with self.subTest(arm=arm),self.assertRaises(InterruptedError):
                self.run_arm(arm,"interrupted",source=lambda:reversed(windows()),selection_end=6,after_window=interrupt)
            self.assertEqual({event["combo_rank"] for event in events},set(range(6)))
            self.assertFalse((self.root/(arm+"-interrupted")/COMMIT_MARKER).exists())
            resumed=self.run_arm(arm,"resumed")
            self.assertEqual((resumed["counts"]["cache_hits"],resumed["counts"]["forecast_calls"]),(6,9))
            clean=run_stream_arm(lambda:iter(windows()),self.manifest_path,specs(),arm=arm,
                cache_root=self.root/(arm+"-clean-cache"),output_dir=self.root/(arm+"-clean"),scorer=score)
            self.assertEqual(resumed["output_manifest"]["logical_digests"],clean["output_manifest"]["logical_digests"])

    def test_unknown_changed_duplicate_and_missing_sources_fail_before_output_commit(self):
        calls=[]
        forecasts=[(specs()[0][0],lambda inputs:(calls.append(inputs.key),prediction(0)(inputs))[1])]
        unknown=replace(window(0),inputs=replace(window(0).inputs,series_id="unknown"))
        changed=replace(window(0),targets=(999.,None))
        original=window(0)
        changed_history=replace(original,inputs=replace(original.inputs,history=(
            replace(original.inputs.history[0],value=999.),)+original.inputs.history[1:]))
        cases=[("unknown",lambda:iter([unknown]),KeyError,0),
               ("changed",lambda:iter([changed]),ValueError,0),
               ("history",lambda:iter([changed_history]),ValueError,0),
               ("duplicate",lambda:iter([window(0),window(0)]),ValueError,1),
               ("trailing",lambda:iter(windows()+[window(0)]),ValueError,5),
               ("missing",lambda:iter(windows()[:-1]),ValueError,4)]
        for stage,source,exception,expected_calls in cases:
            calls.clear()
            with self.subTest(stage=stage),self.assertRaises(exception):
                self.run_arm("stock_fev",stage,forecasts,source)
            self.assertEqual(len(calls),expected_calls)
            self.assertFalse((self.root/("stock_fev-"+stage)/COMMIT_MARKER).exists())

    def test_zero_selection_does_not_open_source_and_selection_is_bound_to_manifest(self):
        def forbidden_source():
            self.fail("Unselected source should not be opened")
        report=self.run_arm("toolkit","empty",source=forbidden_source,selection_end=0)
        self.assertEqual(report["counts"]["source_generated"],0)
        self.assertEqual(report["output_manifest"]["counts"]["rows"],0)
        with SQLiteWindowManifest(self.manifest_path) as manifest:
            self.assertEqual(report["selection"]["manifest_sha256"],manifest.fingerprint())
        for invalid in (-1,16,True):
            with self.subTest(selection=invalid),self.assertRaises(ValueError):
                self.run_arm("toolkit","bad-selection",selection_end=invalid)

    def test_generator_releases_window_and_history_before_next_item(self):
        references=[]
        order=range(5)
        def streamed():
            for index in order:
                gc.collect()
                self.assertTrue(all(ref() is None for ref in references))
                item=window(index)
                references.append(weakref.ref(item))
                references.extend(weakref.ref(obs) for obs in item.inputs.history)
                yield item
                del item
        report=self.run_arm("toolkit","release",source=streamed)
        self.assertEqual(report["counts"]["completed"],15)
        order=reversed(range(5))
        partial=self.run_arm("toolkit","release-prefix",source=streamed,selection_end=1)
        self.assertEqual(partial["counts"]["source_generated"],5)
        gc.collect()
        self.assertTrue(all(ref() is None for ref in references))

    def test_aggregate_scoring_reads_committed_tensors_inside_timing_and_reuses_forecasts(self):
        clock=[0.]
        def aggregate(destination,manifest,specifications):
            self.assertTrue((destination/COMMIT_MARKER).exists())
            total=0.
            with CommittedForecastReader(destination,verify_files=False) as reader:
                for spec in specifications:
                    for item in windows():
                        total+=sum(reader.get(spec,item.inputs.key,2).point)
            clock[0]+=2.5
            return {"sum_points":total}
        with patch("tfm_toolkit.tools.evaluation.rolling_forecast_backtests.streaming_execution.perf_counter",
                   side_effect=lambda:clock[0]):
            cold=self.run_arm("toolkit","aggregate-cold",output_scorer=aggregate)
        self.assertEqual(cold["elapsed_seconds"],2.5)
        self.assertEqual(cold["output_scores"],{"sum_points":180.})
        def forbidden(inputs):
            self.fail("Aggregate scorer revision must not trigger inference")
        warm=self.run_arm("toolkit","aggregate-warm",[(spec,forbidden) for spec,_ in specs()],
            output_scorer=lambda *args: {"revised_sum_points":aggregate(*args)["sum_points"]*2})
        self.assertEqual((warm["counts"]["cache_hits"],warm["counts"]["forecast_calls"]),(15,0))
        self.assertEqual(warm["output_scores"],{"revised_sum_points":360.})
        self.assertEqual(cold["output_manifest"]["logical_digests"],warm["output_manifest"]["logical_digests"])

    def test_checkpoint_callback_time_is_explicitly_excluded(self):
        clock=[0.]
        events=[]
        def checkpoint(event):
            events.append(event)
            clock[0]+=10.
        with patch("tfm_toolkit.tools.evaluation.rolling_forecast_backtests.streaming_execution.perf_counter",
                   side_effect=lambda:clock[0]):
            report=self.run_arm("stock_fev","checkpoint-clock",after_window=checkpoint)
        self.assertEqual(report["checkpoint_seconds"],150.)
        self.assertEqual(report["elapsed_seconds"],0.)
        self.assertTrue(all(event["elapsed_seconds"]==0. for event in events))


if __name__=="__main__":
    unittest.main()
