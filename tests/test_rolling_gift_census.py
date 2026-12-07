"""Small processed-source census fixtures; no original data, model or network."""

from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch
import weakref

import numpy as np
import pandas as pd

from tfm_toolkit.tools.evaluation.rolling_forecast_backtests import gift_census, replay
from tfm_toolkit.tools.evaluation.rolling_forecast_backtests.gift_sources import GiftWindowSource

try:
    READY = version("gluonts") == "0.15.1"
except PackageNotFoundError:
    READY = False


class TinyDataset:
    prediction_length = 2
    windows = 3
    def __init__(self,frequency="D",expanded=False,start="2020-01-01"):
        from gluonts.dataset.common import ListDataset
        self.freq = frequency
        entries = []
        for dim in range(2 if expanded else 1):
            values = np.arange(12,dtype=np.float32)+dim
            values[1] = values[-1] = np.nan
            entries.append(dict(item_id="series_dim"+str(dim),start=pd.Period(start,freq=frequency),target=values))
        self.gluonts_dataset = ListDataset(entries,freq=frequency)
    @property
    def test_data(self):
        from gluonts.dataset.split import split
        _,template = split(self.gluonts_dataset,offset=-6)
        return template.generate_instances(prediction_length=2,windows=3,distance=2)


def source(configuration="fixture/D/short",expanded=False,frequency="D",start="2020-01-01",extra=None):
    return GiftWindowSource(TinyDataset(frequency,expanded,start),configuration,
        dict(fixture=True,configuration=configuration,upstream_to_univariate=expanded,**(extra or {})))


@unittest.skipUnless(READY,"Requires pinned optional GluonTS0.15.1")
class GiftCensusTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)

    def test_exact_upstream_expanded_counts_and_lengths_without_observation_construction(self):
        value = source(expanded=True)
        expected = list(value.official_windows())
        with patch.object(value,"official_windows",side_effect=AssertionError("No Observation path")), \
                patch.object(replay.Observation,"__post_init__",side_effect=AssertionError("No Observations")):
            result = gift_census.census_source(value,scan_missing=True,scratch_dir=self.root / "scratch")
        self.assertEqual(result["processed_series"],2)
        self.assertEqual(result["windows"],len(expected))
        self.assertEqual(result["expected_windows"],6)
        self.assertEqual(result["history_observations"],sum(len(w.inputs.history) for w in expected))
        self.assertEqual((result["history_length_min"],result["history_length_max"]),(6,10))
        self.assertEqual(result["target_positions"],sum(len(w.targets) for w in expected))
        self.assertEqual(result["processed_target_observations"],24)
        self.assertEqual((result["processed_missing_targets"],result["forecast_missing_targets"]),(4,2))
        self.assertIsNone(result["history_missing_targets"])
        self.assertEqual(list((self.root / "scratch").iterdir()),[])
        self.assertTrue(result["source_identity"]["upstream_to_univariate"])

    def test_default_missing_counts_do_not_scan_arrays(self):
        with patch.object(gift_census,"_missing",side_effect=AssertionError("No value scan requested")):
            result = gift_census.census_source(source())
        self.assertIsNone(result["processed_missing_targets"])
        self.assertIsNone(result["forecast_missing_targets"])
        self.assertEqual(result["missing_scan_policy"],"not scanned")

    def test_actual_period_coordinates_handle_multiplied_and_far_year_frequencies(self):
        for frequency,start in (("15min","2020-01-01"),("M","2020-01-01"),("Y-DEC","2500-01-01")):
            with self.subTest(frequency=frequency):
                value = source(frequency=frequency,start=start)
                expected = list(value.official_windows())
                result = gift_census.census_source(value)
                self.assertEqual(result["windows"],3)
                self.assertEqual(result["history_observations"],sum(len(w.inputs.history) for w in expected))
                self.assertEqual(result["target_positions"],6)

    def test_invalid_processed_series_duplicate_windows_or_incomplete_population_rejected(self):
        base = TinyDataset()
        entry = next(iter(base.gluonts_dataset))
        cases = [SimpleNamespace(freq="D",prediction_length=2,windows=3,gluonts_dataset=[{**entry,"target":entry["target"].astype(np.float64)}],test_data=[]),
            SimpleNamespace(freq="D",prediction_length=2,windows=3,gluonts_dataset=[entry,entry],test_data=[]),
            SimpleNamespace(freq="D",prediction_length=2,windows=3,gluonts_dataset=[],test_data=[])]
        pairs = list(base.test_data)
        cases.extend([SimpleNamespace(freq="D",prediction_length=2,windows=3,gluonts_dataset=base.gluonts_dataset,test_data=[pairs[0],pairs[0],pairs[2]]),
                      SimpleNamespace(freq="D",prediction_length=2,windows=3,gluonts_dataset=base.gluonts_dataset,test_data=pairs[:2])])
        for index,dataset in enumerate(cases):
            with self.subTest(case=index),self.assertRaises(ValueError):
                gift_census.census_source(GiftWindowSource(dataset,"fixture/D/short",{}))

    def report_context(self,loader):
        names = ["fixture/D/short","fixture/D/long"]+[f"other_{i}/D/short" for i in range(95)]
        self.staged = self.root / "stage.json"
        self.staged.write_text("{}")
        self.identity = dict(gift_revision=gift_census.GIFT_REVISION,gift_manifest_sha256="pinned-csv",
            data_revision="revision",verified_data_manifest_sha256=sha256(self.staged.read_bytes()).hexdigest(),
            source_code_sha256="a"*64)
        patches = [patch.object(gift_census.gift_replay,"manifest",return_value=(names,"pinned-csv")),
            patch.object(gift_census,"version",side_effect=lambda name:"0.15.1" if name == "gluonts" else "fixture"),
            patch.object(gift_census.GiftWindowSource,"from_pinned",side_effect=loader)]
        for item in patches:
            item.start()
            self.addCleanup(item.stop)
        return names[:2]

    def test_sequential_source_release_atomic_report_and_both_prefix_orders(self):
        sources = []
        def loader(checkout,data_root,configuration,revision,manifest):
            self.assertTrue(all(reference() is None for reference in sources))
            value = source(configuration,expanded=configuration.endswith("long"),extra=self.identity)
            sources.append(weakref.ref(value))
            return value
        selected = self.report_context(loader)
        output = self.root / "census.json"
        result = gift_census.run_census("gift","data","revision",self.staged,output,
            configurations=selected,toolkit_commit="c"*40)
        self.assertEqual(json.loads(output.read_text()),result)
        self.assertEqual(result["status"],"complete")
        self.assertFalse(result["full97_complete"])
        self.assertFalse(result["goal_completion_claimed"])
        self.assertEqual(result["totals"]["windows"],9)
        self.assertEqual(result["totals"]["three_profile_combinations"],27)
        self.assertEqual([r["manifest_window_offset"] for r in result["results"]],[0,3])
        self.assertEqual([r["canonical_window_offset"] for r in result["results"]],[6,0])
        self.assertTrue(all(reference() is None for reference in sources))

    def test_failure_preserves_exact_error_and_completed_partial_counts_without_canonical_offsets(self):
        def loader(checkout,data_root,configuration,revision,manifest):
            if configuration.endswith("long"):
                raise ValueError("pinned source digest differs")
            return source(configuration,extra=self.identity)
        selected = self.report_context(loader)
        output = self.root / "partial.json"
        with self.assertRaisesRegex(ValueError,"pinned source digest differs"):
            gift_census.run_census("gift","data","revision",self.staged,output,
                configurations=selected,toolkit_commit="c"*40)
        result = json.loads(output.read_text())
        self.assertEqual(result["status"],"failed")
        self.assertEqual(result["configurations_completed"],1)
        self.assertEqual(result["totals"]["windows"],3)
        self.assertEqual(result["failed_configuration"],selected[1])
        self.assertEqual(result["error"],"pinned source digest differs")
        self.assertIsNone(result["results"][0]["canonical_window_offset"])

    def test_one_report_cannot_mix_snapshot_or_loader_identities(self):
        change = {}
        def loader(checkout,data_root,configuration,revision,manifest):
            identity = {**self.identity,**(change if configuration.endswith("long") else {})}
            return source(configuration,extra=identity)
        selected = self.report_context(loader)
        for field,value in (("data_revision","changed"),("source_code_sha256","b"*64)):
            change.clear()
            change[field] = value
            output = self.root / (field+".json")
            with self.subTest(field=field),self.assertRaises(ValueError):
                gift_census.run_census("gift","data","revision",self.staged,output,
                    configurations=selected,toolkit_commit="c"*40)
            partial = json.loads(output.read_text())
            self.assertEqual(partial["status"],"failed")
            self.assertEqual(partial["configurations_completed"],1)
            self.assertFalse(partial["full97_complete"])

    def test_cli_arguments_reach_census_without_loading_models_or_datasets(self):
        arguments = ["gift_census","--gift-checkout","gift","--data-root","data","--data-revision","revision",
            "--data-manifest","stage.json","--output",str(self.root / "out.json"),
            "--configuration","fixture/D/short","--scan-missing","--scratch-dir",str(self.root),"--toolkit-commit","c"*40]
        with patch("sys.argv",arguments),patch.object(gift_census,"run_census") as run:
            gift_census.main()
        self.assertEqual(run.call_args.kwargs["configurations"],["fixture/D/short"])
        self.assertTrue(run.call_args.kwargs["scan_missing"])
        self.assertEqual(run.call_args.kwargs["toolkit_commit"],"c"*40)


if __name__ == "__main__":
    unittest.main()
