"""Tiny real GluonTS/FEV adapters; no Hub data, checkpoints or inference."""

from dataclasses import replace
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import gc
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import weakref

import numpy as np
import pandas as pd

from tfm_toolkit.tools.evaluation.rolling_forecast_backtests import Forecast, ForecastSpec
from tfm_toolkit.tools.evaluation.rolling_forecast_backtests import gift_sources
from tfm_toolkit.tools.evaluation.rolling_forecast_backtests.gift_sources import GiftWindowSource, score_gift_output
from tfm_toolkit.tools.evaluation.rolling_forecast_backtests.model_workload import _safe
from tfm_toolkit.tools.evaluation.rolling_forecast_backtests.official import official_metrics, quantile_forecast
from tfm_toolkit.tools.evaluation.rolling_forecast_backtests.streaming_sink import StreamingOutputSink
from tfm_toolkit.tools.evaluation.rolling_forecast_backtests.window_manifest import SQLiteWindowManifest

try:
    READY=version("gluonts")=="0.15.1" and version("fev")=="0.10.0"
except PackageNotFoundError:
    READY=False


class TinyDataset:
    prediction_length=2
    windows=2
    target_dim=1
    def __init__(self,freq="D",expanded=False):
        from gluonts.dataset.common import ListDataset
        self.freq=freq
        entries=[]
        for identity,length in (("B",14),("A",16)):
            for dim in range(2 if expanded else 1):
                values=(np.arange(length,dtype=np.float32)+dim)/3
                values[3]=np.nan
                values[-1]=np.nan
                entries.append(dict(item_id=identity+("_dim"+str(dim) if expanded else ""),
                                    start=pd.Period("2020-01-01",freq=freq),target=values))
        self.gluonts_dataset=ListDataset(entries,freq=freq)
    @property
    def test_data(self):
        from gluonts.dataset.split import split
        _,template=split(self.gluonts_dataset,offset=-4)
        return template.generate_instances(prediction_length=2,windows=2,distance=2)


def prediction(window,offset=0.,deciles=True):
    value=next(o.value for o in reversed(window.inputs.history) if o.value is not None)+offset
    levels=tuple(i/10 for i in range(1 if deciles else 2,10))
    return Forecast((value+.5,)*2,tuple((q,(value+q,)*2) for q in levels))


@unittest.skipUnless(READY,"Requires pinned optional GluonTS0.15.1 and FEV0.10.0")
class GiftSourceTests(unittest.TestCase):
    def test_native_and_official_match_all_rows_across_anchored_frequencies(self):
        for freq in ("D","M","Q-DEC","W-SUN","15min"):
            with self.subTest(freq=freq),tempfile.TemporaryDirectory() as directory:
                source=GiftWindowSource(TinyDataset(freq,expanded=True),"tiny/"+freq+"/short",{"fixture":True})
                with self.assertRaisesRegex(RuntimeError,"export_fev"):
                    source.native_fev_windows()
                identity_before_export=source.provenance
                info=source.export_fev(Path(directory)/"source.parquet",batch_series=2)
                self.assertEqual(source.provenance,identity_before_export)
                detached=source.provenance
                detached["fixture"]=False
                self.assertTrue(source.provenance["fixture"])
                actual=list(source.native_fev_windows())
                expected=list(source.official_windows())
                self.assertEqual(sorted(actual,key=lambda w:w.inputs.key),sorted(expected,key=lambda w:w.inputs.key))
                self.assertNotEqual([w.inputs.key for w in actual],[w.inputs.key for w in expected])
                self.assertEqual({w.inputs.series_id for w in actual},{"A_dim0","A_dim1","B_dim0","B_dim1"})
                self.assertEqual((source.native_coverage.native_windows,source.native_coverage.serialized_windows),(8,0))
                self.assertEqual(info["maximum_buffered_series"],2)
                self.assertEqual(info["series"],4)
                before=Path(info["path"]).read_bytes()
                with self.assertRaises(FileExistsError):
                    source.export_fev(info["path"])
                self.assertEqual(before,Path(info["path"]).read_bytes())

    def test_export_releases_processed_input_arrays_and_cleans_interrupted_stage(self):
        references=[]
        class Entries:
            def __iter__(self):
                for index in range(5):
                    gc.collect()
                    self.assert_released()
                    values=np.arange(12,dtype=np.float32)
                    references.append(weakref.ref(values))
                    entry=dict(item_id=str(index),start=pd.Period("2020-01-01",freq="D"),target=values)
                    yield entry
                    del entry,values
            def assert_released(self):
                if any(ref() is not None for ref in references):
                    raise AssertionError("prior source array retained")
        dataset=SimpleNamespace(freq="D",prediction_length=2,windows=2,gluonts_dataset=Entries())
        with tempfile.TemporaryDirectory() as directory:
            source=GiftWindowSource(dataset,"tiny/D/short",{})
            result=source.export_fev(Path(directory)/"bounded.parquet",batch_series=2)
            self.assertEqual(result["maximum_buffered_series"],2)
            gc.collect()
            self.assertTrue(all(ref() is None for ref in references))
            def interrupted():
                yield dict(item_id="A",start=pd.Period("2020-01-01",freq="D"),target=np.arange(12,dtype=np.float32))
                raise InterruptedError("stream interrupted")
            dataset.gluonts_dataset=interrupted()
            with self.assertRaises(InterruptedError):
                source.export_fev(Path(directory)/"failed.parquet")
            self.assertEqual([p.name for p in Path(directory).iterdir()],["bounded.parquet"])
            with self.assertRaisesRegex(RuntimeError,"export_fev"):
                source.native_fev_windows()

    def test_pinned_loader_binds_actual_bytes_expands_upstream_and_restores_environment(self):
        configuration="saugeen/D/short"
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            code=root/"gift/src/gift_eval/data.py"
            code.parent.mkdir(parents=True)
            code.write_text('import os\nclass Dataset:\n def __init__(self,name,term,to_univariate,storage_env_var):\n  self.target_dim=1 if to_univariate else 2\n  self.freq="D"; self.prediction_length=2; self.windows=2\n  self.variable=storage_env_var; self.loaded_root=os.environ[storage_env_var]\n')
            data=root/"data/saugeenday/D"
            data.mkdir(parents=True)
            for name,value in (("dataset_info.json",b"{}"),("state.json",b"{}"),("data.arrow",b"fixture bytes")):
                (data/name).write_bytes(value)
            records=[dict(path="saugeenday/D/"+p.name,bytes=p.stat().st_size,sha256=sha256(p.read_bytes()).hexdigest()) for p in sorted(data.iterdir())]
            staged=root/"stage.json"
            staged.write_text(json.dumps(dict(state="verified",dataset="Salesforce/GiftEval",data_revision="rev",
                manifest_sha256="csv",configurations=[configuration],files=records,
                verified_manifest_sha256=sha256(json.dumps(records,sort_keys=True).encode()).hexdigest())))
            with patch.object(gift_sources.gift_replay,"manifest",return_value=([configuration],"csv")), \
                 patch.object(gift_sources.subprocess,"check_output",return_value=code.read_bytes()):
                source=GiftWindowSource.from_pinned(root/"gift",root/"data",configuration,"rev",staged)
                self.assertTrue(source.provenance["upstream_to_univariate"])
                self.assertEqual(source.dataset.loaded_root,str(root/"data"))
                self.assertNotIn(source.dataset.variable,os.environ)
                self.assertEqual(source.provenance["selected_files"],records)
                (data/"data.arrow").write_bytes(b"corrupted bytes")
                with patch.object(gift_sources,"_load_verified_module") as loader:
                    with self.assertRaisesRegex(ValueError,"Consumed Arrow"):
                        GiftWindowSource.from_pinned(root/"gift",root/"data",configuration,"rev",staged)
                    loader.assert_not_called()
            with patch.object(gift_sources.gift_replay,"manifest",side_effect=ValueError("source pin differs")):
                with self.assertRaisesRegex(ValueError,"source pin"):
                    GiftWindowSource.from_pinned(root/"gift",root/"data",configuration,"rev",staged)

    def build_scoring(self,root,*,missing_quantile=False,wrong_key=False,point_statistic="median",wrong_point=False):
        source=GiftWindowSource(TinyDataset(),"tiny/D/short",{"data":"tiny"})
        source.export_fev(root/"source.parquet",batch_series=1)
        official=list(source.official_windows())
        path=root/"windows.sqlite"
        SQLiteWindowManifest.build(path,iter(official),source.provenance).close()
        specifications=[ForecastSpec("fixture:native","1","1",json.dumps(dict(point_statistic=point_statistic,setting=i))) for i in range(3)]
        output=root/"output"
        with StreamingOutputSink(output,batch_rows=7) as sink:
            for offset,spec in enumerate(specifications):
                for index,window in enumerate(source.native_fev_windows()):
                    if wrong_key and index==0:
                        window=replace(window,inputs=replace(window.inputs,series_id="unknown"))
                    forecast=prediction(window,offset,not missing_quantile)
                    if wrong_point:
                        forecast=replace(forecast,point=tuple(v+1. for v in forecast.point))
                    sink.append(window,spec,forecast,{"fixture":0.})
        return source,official,path,specifications,output

    def test_both_native_median_declarations_enforce_point_quantile_equality(self):
        for declaration in ("median", "native median"):
            for wrong_point in (False, True):
                with self.subTest(declaration=declaration,wrong_point=wrong_point), tempfile.TemporaryDirectory() as directory:
                    source,_,path,specifications,output=self.build_scoring(Path(directory),point_statistic=declaration,wrong_point=wrong_point)
                    if wrong_point:
                        with self.assertRaisesRegex(ValueError,"native median differs"):
                            score_gift_output(source,output,specifications,path)
                    else:
                        self.assertEqual(score_gift_output(source,output,specifications,path)["forecast_calls"],0)

    def test_saved_native_order_is_scored_in_upstream_order_with_exact_populations(self):
        with tempfile.TemporaryDirectory() as directory:
            source,windows,path,specifications,output=self.build_scoring(Path(directory))
            result=score_gift_output(source,output,specifications,path)
            self.assertEqual(result["populations"],dict(windows=4,valid_targets=6,missing_targets=2))
            self.assertEqual(result["forecast_calls"],0)
            actual={r["forecast_id"]:r["metrics"] for r in result["results"]}
            from tfm_toolkit.tools.evaluation.rolling_forecast_backtests.model_workload import forecast_id
            for offset,spec in enumerate(specifications):
                baseline=official_metrics(source.dataset.test_data,[quantile_forecast(w,prediction(w,offset),frequency="D") for w in windows],frequency="D")
                expected=_safe({name:float(baseline[name].iloc[0]) for name in baseline.columns})
                self.assertEqual(actual[forecast_id(spec)],expected)
            with patch.object(source,"official_windows",side_effect=AssertionError("scorer must not construct Observations")):
                self.assertEqual(score_gift_output(source,output,specifications,path,verify_files=False)["populations"],result["populations"])

    def test_scoring_binds_immutable_source_identity_in_wrapped_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            source,windows,path,specifications,output=self.build_scoring(Path(directory))
            wrapped=Path(directory)/"wrapped.sqlite"
            SQLiteWindowManifest.build(wrapped,iter(windows),{"source_identity":source.provenance,"workload":"annotated"}).close()
            self.assertEqual(score_gift_output(source,output,specifications,wrapped)["populations"]["windows"],4)
            unrelated=GiftWindowSource(source.dataset,source.configuration,{"different":"source revision"})
            with self.assertRaisesRegex(ValueError,"source identity"):
                score_gift_output(unrelated,output,specifications,path)

    def test_wrong_targets_missing_window_keys_and_missing_decile_fail(self):
        for failure in ("targets","key","quantile"):
            with self.subTest(failure=failure),tempfile.TemporaryDirectory() as directory:
                source,windows,path,specifications,output=self.build_scoring(Path(directory),
                    missing_quantile=failure=="quantile",wrong_key=failure=="key")
                if failure=="targets":
                    replacement=TinyDataset()
                    entries=list(replacement.gluonts_dataset)
                    entries[0]["target"][-4]+=.25
                    from gluonts.dataset.common import ListDataset
                    replacement.gluonts_dataset=ListDataset(entries,freq="D")
                    source.dataset=replacement
                with self.assertRaises((ValueError,KeyError)):
                    score_gift_output(source,output,specifications,path)


if __name__=="__main__":
    unittest.main()
