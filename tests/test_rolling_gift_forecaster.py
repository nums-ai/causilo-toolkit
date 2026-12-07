"""Tiny fake-provider contracts for stable, cutoff-safe native GIFT profiles."""

from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
from types import ModuleType, SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from tfm_toolkit.tools.evaluation.rolling_forecast_backtests import ArtifactCache, Observation, Window, backtest
from tfm_toolkit.tools.evaluation.rolling_forecast_backtests.model_workload import forecast_id
from tfm_toolkit.tools.evaluation.rolling_forecast_backtests.studio import gift_forecaster as factory


STATE = {}


class FakeBuilder:
    def __init__(self, **kwargs):
        STATE["builders"].append(kwargs)

    def build(self, history, *, cutoff, horizon, freq, series_id):
        STATE["history"].append(history.copy())
        STATE["frequencies"].append(freq)
        dates = pd.date_range(cutoff,periods=horizon+1,freq=freq)[1:]
        query = pd.DataFrame(dict(series_id=[series_id]*horizon, origin=[cutoff]*horizon,
                                  timestamp=dates, horizon=range(1,horizon+1)))
        if STATE.get("bad_provenance"):
            query.loc[0,"series_id"] = "wrong-source"
        return SimpleNamespace(X_context=pd.DataFrame({"horizon":[1]}),
            y_context=pd.Series([history.iloc[-1]]), X_query=pd.DataFrame({"horizon":range(1,horizon+1)}),
            context_keys=pd.DataFrame(dict(series_id=[series_id],origin=[history.index[-2]],
                timestamp=[history.index[-1]],horizon=[1])), query_keys=query)


def raw_prediction(owner, y, query, levels):
    STATE["native_calls"].append((id(owner),float(y.iloc[-1]),len(query)))
    return np.asarray([[float(y.iloc[-1])+i+q for i in range(len(query))] for q in levels])


class FakeCausilo:
    def __init__(self, checkpoint, *, device, seed, reuse_weights):
        STATE["created"].append(dict(backend="causilo",checkpoint=checkpoint,device=device,seed=seed,reuse_weights=reuse_weights))

    def forecast_quantiles(self, xc, yc, xq, levels):
        return raw_prediction(self,yc,xq,levels)


class FakeKumo:
    def __init__(self, *, device, seed):
        STATE["created"].append(dict(backend="kumo",device=device,seed=seed))

    def prepare_quantiles(self, xc, yc, levels):
        return lambda xq:raw_prediction(self,yc,xq,levels)


def selected_checkpoint():
    STATE["cache_checks"] += 1
    return STATE["selected_checkpoint"]


def fixture(frequency="D", horizon=2, last=11.):
    start = pd.Period("2020-01-01",freq=frequency)
    observed = [Observation(int((start+i).ordinal),float(i) if i != 11 else last,
                            int((start+i).ordinal)) for i in range(12)]
    return Window.from_observations(configuration=f"fixture/{frequency}/short",series_id="series",target="target",
        origin=int((start+11).ordinal),timestamps=[int((start+i).ordinal) for i in range(12,12+horizon)],
        targets=[0.]*horizon,observations=observed)


class GiftForecasterTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.repo = self.root / "dependencies"
        self.repo.mkdir()
        STATE.clear()
        STATE.update(builders=[],history=[],frequencies=[],created=[],native_calls=[],cache_checks=0)
        runtime = ModuleType("_rolling_gift_fake_runtime")
        runtime.FakeBuilder,runtime.FakeCausilo,runtime.FakeKumo = FakeBuilder,FakeCausilo,FakeKumo
        runtime.selected_checkpoint = selected_checkpoint
        self.sources = dict(context=b"from _rolling_gift_fake_runtime import FakeBuilder as ForecastContextBuilder\n",
            providers=b"from _rolling_gift_fake_runtime import FakeCausilo as CausiloBackend, FakeKumo as KumoTabularBackend, selected_checkpoint as kumo_checkpoint\n")
        for name,path in factory.SOURCE_PATHS.items():
            file = self.repo / path
            file.parent.mkdir(parents=True,exist_ok=True)
            file.write_bytes(self.sources[name])
        self.git("init","-q")
        self.git("add",".")
        self.git("-c","user.name=Fixture","-c","user.email=fixture@example.invalid","commit","-qm","fixture source")
        self.commit = self.git("rev-parse","HEAD").strip()
        self.manifest = dict(dependencies={name:dict(repository=factory.SOURCE_REPOSITORY,path=path,
            git_commit=self.commit,source_sha256=sha256(self.sources[name]).hexdigest()) for name,path in factory.SOURCE_PATHS.items()})
        self.checkpoint = self.root / "weights.bin"
        self.checkpoint.write_bytes(b"tiny approved fixture")
        STATE["selected_checkpoint"] = str(self.checkpoint)
        self.pins = {name:{**pin,"sha256":sha256(self.checkpoint.read_bytes()).hexdigest(),
                          "bytes":self.checkpoint.stat().st_size} for name,pin in factory.PINS.items()}
        self.versions = {}
        def installed(package):
            pin = next(pin for pin in self.pins.values() if pin["package"] == package)
            direct = dict(vcs_info=dict(vcs="git",commit_id=STATE.get("vendor_revision",pin["code_revision"])))
            return SimpleNamespace(read_text=lambda path:json.dumps(direct))
        patches = [patch.dict("sys.modules",_rolling_gift_fake_runtime=runtime),
            patch.dict(factory.PINS,self.pins),patch.object(factory,"distribution",side_effect=installed),
            patch.object(factory,"version",side_effect=lambda package:self.versions.get(package,"fixture-version"))]
        for item in patches:
            item.start()
            self.addCleanup(item.stop)

    def git(self,*args):
        return subprocess.check_output(["git","-C",str(self.repo),*args],text=True)

    def build(self,backend="causilo",**kwargs):
        return factory.build_native_suite(backend,self.checkpoint,self.manifest,self.repo,**kwargs)

    def test_build_validates_metadata_without_models_or_cuda_imports_and_ids_survive_relocation(self):
        with patch.dict("sys.modules",torch=None,causilo=None,sdm=None):
            original,changed,proof = self.build()
        self.assertEqual(STATE["created"],[])
        self.assertEqual(proof["forecasts_computed_during_build"],0)
        self.assertEqual([p["backend_setup"]["construction_count"] for p in proof["profile_setup"]],[0]*4)
        copied_repo = self.root / "relocated"
        shutil.copytree(self.repo,copied_repo)
        copied_weight = self.root / "elsewhere.bin"
        shutil.copyfile(self.checkpoint,copied_weight)
        other,revised,relocated = factory.build_native_suite("causilo",copied_weight,self.manifest,copied_repo)
        self.assertEqual([forecast_id(s) for s,_ in original]+[forecast_id(changed[0])],
                         [forecast_id(s) for s,_ in other]+[forecast_id(revised[0])])
        settings = json.loads(original[0][0].settings_json)
        for key in ("frequency","horizon","dataset_revision","checkpoint_path","dependency_root"):
            self.assertNotIn(key,settings)
        self.assertNotIn(str(self.root),original[0][0].settings_json)
        self.assertNotEqual(proof["dependency_root"],relocated["dependency_root"])

    def test_frequency_horizon_caps_median_and_fresh_context_without_stale_backend(self):
        original,_,proof = self.build(max_context_rows=6)
        spec,forecast = original[0]
        identity = forecast_id(spec)
        for frequency,horizon,last in (("D",1,11.),("H",2,22.),("M",8,33.)):
            value = fixture(frequency,horizon,last)
            result = forecast(value.inputs)
            self.assertEqual(result.point,tuple(last+i+.5 for i in range(horizon)))
            self.assertEqual(tuple(q for q,_ in result.quantiles),factory.LEVELS)
        self.assertEqual([r["max_rows_per_horizon"] for r in STATE["builders"]],[4,3,1])
        self.assertEqual(len(STATE["created"]),1)
        self.assertEqual(len({record[0] for record in STATE["native_calls"]}),1)
        self.assertEqual([record[1] for record in STATE["native_calls"]],[11.,22.,33.])
        self.assertEqual(forecast_id(spec),identity)
        self.assertTrue(all(r["reuse"] is False and r["pad_initial_lags"] is True and r["lags"] == (0,1,2,7)
                            for r in STATE["builders"]))
        self.assertEqual(proof["profile_setup"][0]["backend_setup"]["native_call_attempts"],3)

    def test_unavailable_inputs_or_bad_builder_provenance_fail_before_backend_creation_or_invocation(self):
        original,_,_ = self.build()
        forecast = original[0][1]
        value = fixture()
        x = value.inputs
        bad = replace(x,history=x.history+(Observation(x.timestamps[0],999.,x.timestamps[0]),))
        with self.assertRaises(ValueError):
            forecast(bad)
        STATE["bad_provenance"] = True
        with self.assertRaises(ValueError):
            forecast(x)
        self.assertEqual(STATE["created"],[])
        STATE["bad_provenance"] = False
        forecast(x)
        calls = len(STATE["native_calls"])
        STATE["bad_provenance"] = True
        with self.assertRaises(ValueError):
            forecast(x)
        self.assertEqual(len(STATE["native_calls"]),calls)

    def test_released_prefix_missing_policy_and_unchanged_artifacts_skip_native_calls(self):
        original,_,_ = self.build()
        spec,forecast = original[0]
        value = fixture()
        history = tuple(replace(o,value=None) if i in (0,1,11) else o for i,o in enumerate(value.inputs.history))
        value = replace(value,inputs=replace(value.inputs,history=history))
        cache = ArtifactCache(self.root / "cache")
        cold = backtest([value],spec=spec,forecast=forecast,cache=cache)
        warmed = backtest([replace(value,targets=(-1.,-2.))],spec=spec,forecast=forecast,cache=cache)
        self.assertEqual((cold.forecast_calls,warmed.forecast_calls,warmed.cache_hits),(1,0,1))
        self.assertEqual(len(STATE["native_calls"]),1)
        self.assertEqual(STATE["history"][0].iloc[:3].tolist(),[0.,0.,2.])
        self.assertEqual(STATE["history"][0].iloc[-1],10.)

    def test_kumo_cache_binding_checked_lazily_and_one_provider_is_reused(self):
        original,_,proof = self.build("kumo")
        forecast = original[0][1]
        self.assertEqual(STATE["cache_checks"],0)
        for last in (11.,22.):
            self.assertEqual(forecast(fixture(last=last).inputs).point,(last+.5,last+1.5))
        self.assertEqual(STATE["cache_checks"],1)
        self.assertEqual(len(STATE["created"]),1)
        self.assertEqual(STATE["created"][0]["backend"],"kumo")
        self.assertEqual(proof["profile_setup"][0]["backend_setup"]["construction_count"],1)
        # A separately built lazy profile cannot verify one file and load another.
        other,_,_ = self.build("kumo")
        wrong = self.root / "wrong.bin"
        wrong.write_bytes(self.checkpoint.read_bytes())
        STATE["selected_checkpoint"] = str(wrong)
        with self.assertRaisesRegex(ValueError,"different cache checkpoint"):
            other[0][1](fixture().inputs)
        self.assertEqual(len(STATE["created"]),1)

    def test_checkpoint_vendor_source_bytes_and_declared_git_head_are_enforced(self):
        self.checkpoint.write_bytes(b"damaged")
        with self.assertRaisesRegex(ValueError,"checkpoint checksum"):
            self.build()
        self.checkpoint.write_bytes(b"tiny approved fixture")
        STATE["vendor_revision"] = "bad"
        with self.assertRaisesRegex(ValueError,"pinned Git revision"):
            self.build()
        STATE.pop("vendor_revision")
        path = self.repo / factory.SOURCE_PATHS["context"]
        changed = self.sources["context"] + b"# uncommitted\n"
        path.write_bytes(changed)
        with self.assertRaisesRegex(ValueError,"source checksum"):
            self.build()
        self.manifest["dependencies"]["context"]["source_sha256"] = sha256(changed).hexdigest()
        with self.assertRaisesRegex(ValueError,"declared Git blob"):
            self.build()
        path.write_bytes(self.sources["context"])
        self.manifest["dependencies"]["context"]["source_sha256"] = sha256(self.sources["context"]).hexdigest()
        self.git("-c","user.name=Fixture","-c","user.email=fixture@example.invalid","commit","--allow-empty","-qm","new HEAD")
        with self.assertRaisesRegex(ValueError,"checkout HEAD"):
            self.build()
        self.assertEqual(STATE["created"],[])

    def test_runtime_seed_and_cap_changes_invalidate_stable_specs_without_calling_models(self):
        original,changed,_ = self.build()
        ids = [forecast_id(spec) for spec,_ in original]+[forecast_id(changed[0])]
        self.assertEqual(len(set(ids)),4)
        for kwargs in (dict(seed=7),dict(max_context_rows=1024)):
            other,_,_ = self.build(**kwargs)
            self.assertNotEqual(forecast_id(original[0][0]),forecast_id(other[0][0]))
        self.versions["numpy"] = "changed-runtime"
        other,_,_ = self.build()
        self.assertNotEqual(forecast_id(original[0][0]),forecast_id(other[0][0]))
        self.assertEqual(STATE["created"],[])

    def test_a_new_valid_tracked_source_commit_changes_spec_identity(self):
        original,_,_ = self.build()
        path = self.repo / factory.SOURCE_PATHS["context"]
        changed = self.sources["context"] + b"# a newly pinned implementation revision\n"
        path.write_bytes(changed)
        self.git("add",".")
        self.git("-c","user.name=Fixture","-c","user.email=fixture@example.invalid","commit","-qm","new pinned source")
        commit = self.git("rev-parse","HEAD").strip()
        for record in self.manifest["dependencies"].values():
            record["git_commit"] = commit
        self.manifest["dependencies"]["context"]["source_sha256"] = sha256(changed).hexdigest()
        updated,_,_ = self.build()
        self.assertNotEqual(forecast_id(original[0][0]),forecast_id(updated[0][0]))
        self.assertEqual(STATE["created"],[])

    def test_invalid_settings_or_frequency_fail_without_model_creation(self):
        for kwargs in (dict(device="cuda:0"),dict(seed=True),dict(row_budgets=(4,4,8)),
                       dict(changed_budget=4),dict(max_context_rows=0)):
            with self.subTest(kwargs=kwargs),self.assertRaises(ValueError):
                self.build(**kwargs)
        original,_,_ = self.build()
        with self.assertRaisesRegex(ValueError,"dataset/frequency/term"):
            original[0][1](replace(fixture().inputs,configuration="no-frequency"))
        self.assertEqual(STATE["created"],[])


if __name__ == "__main__":
    unittest.main()
