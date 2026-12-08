"""Small CPU GluonTS audit of saved synthetic native decile fixtures."""

from dataclasses import asdict, replace
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np

from tfm_toolkit.tools.evaluation.rolling_forecast_backtests import (
    ArtifactCache, Forecast, ForecastSpec, backtest,
)
from tfm_toolkit.tools.evaluation.rolling_forecast_backtests.model_workload import forecast_id
from tfm_toolkit.tools.evaluation.rolling_forecast_backtests.studio.score_native_pilot import (
    CONFIGURATION, DECILES, _validate_native, reconstruct_test_data, score_saved_native_pilot,
)

try:
    REFERENCE_AVAILABLE=version("gluonts")=="0.15.1"
except PackageNotFoundError:
    REFERENCE_AVAILABLE=False


@unittest.skipUnless(REFERENCE_AVAILABLE,"Requires pinned optional GluonTS 0.15.1 reference")
class NativePilotScoringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from gluonts.dataset.common import ListDataset
        from gluonts.dataset.split import split
        from tfm_toolkit.tools.evaluation.rolling_forecast_backtests.official import windows_from_test_data
        cls.temporary=tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.root=Path(cls.temporary.name)
        data=ListDataset([dict(item_id="series-0",start="2000-01-01",
            target=np.sin(np.arange(64)/5).astype(np.float32))],freq="D")
        _,template=split(data,offset=-10)
        test_data=template.generate_instances(prediction_length=2,windows=5,distance=2)
        cls.windows=list(windows_from_test_data(CONFIGURATION,test_data))
        cls.snapshot=cls.root/"native-windows.json"
        cls.snapshot.write_text(json.dumps(dict(schema=1,windows=[asdict(w) for w in cls.windows])))
        cls.cache_root=cls.root/"native-forecast-cache"
        directory=cls.cache_root/"repetition-0/toolkit/cache"
        cls.specs=[ForecastSpec("fixture:native","1","1",json.dumps({"row_budget":n})) for n in (4,8,16)]
        cold=[]
        for i,spec in enumerate(cls.specs):
            def predict(inputs):
                value=inputs.history[-1].value+i
                return Forecast((value+.5,)*2,tuple((q,(value+q,)*2) for q in DECILES))
            cold.extend(backtest(cls.windows,spec=spec,forecast=predict,cache=ArtifactCache(directory)).rows)
        cls.cold_path=cls.cache_root/"repetition-0/toolkit/cold.json"
        cls.cold_path.write_text(json.dumps(dict(rows=cold),sort_keys=True,separators=(",",":")))
        cls.report_path=cls.root/"native-model-workload.json"
        cls.report_path.write_text(json.dumps(dict(scope="bounded model workflow pilot; full97 adoption unverified",
            original_forecasts=[asdict(spec) for spec in cls.specs],
            measurements=[dict(repetition=0,arm="toolkit",scenario="cold",
                canonical_sha256=sha256(cls.cold_path.read_bytes()).hexdigest())])))

    def test_official_window_tensor_metric_and_population_parity(self):
        before={str(path.relative_to(self.root)):sha256(path.read_bytes()).hexdigest()
                for path in self.root.rglob("*") if path.is_file()}
        result=score_saved_native_pilot(self.report_path,self.snapshot,output_root=self.cache_root)
        self.assertEqual((result["windows"],result["valid_targets"],result["missing_targets"]),(5,10,0))
        self.assertEqual((result["forecast_calls"],result["future_exposure_count"]),(0,0))
        self.assertTrue(result["official_window_history_target_key_parity"])
        self.assertEqual(len(result["results"]),3)
        for item in result["results"]:
            self.assertEqual(item["output_rows"],100)
            self.assertEqual(item["frozen"],item["from_cold_rows"])
            self.assertEqual(set(item["absolute_errors"].values()),{0.})
            self.assertEqual(item["quantiles"],list(DECILES))
            self.assertIn("MASE[0.5]",item["frozen"])
            self.assertIn("mean_weighted_sum_quantile_loss",item["frozen"])
        after={str(path.relative_to(self.root)):sha256(path.read_bytes()).hexdigest()
               for path in self.root.rglob("*") if path.is_file()}
        self.assertEqual(before,after)

    def test_reconstruct_rejects_incorrect_history_dates_and_targets(self):
        first=self.windows[0]
        altered=list(self.windows)
        altered[0]=replace(first,targets=(first.targets[0]+.25,first.targets[1]))
        with self.assertRaisesRegex(AssertionError,"reconstructed upstream"):
            reconstruct_test_data(altered)
        altered[0]=replace(first,inputs=replace(first.inputs,
            timestamps=(first.inputs.timestamps[0],first.inputs.timestamps[1]+1)))
        with self.assertRaisesRegex(AssertionError,"reconstructed upstream"):
            reconstruct_test_data(altered)
        with self.assertRaisesRegex(ValueError,"five windows"):
            reconstruct_test_data(self.windows[:-1])

    def test_decile_and_native_median_contracts_are_exact(self):
        correct=Forecast((.5,.5),tuple((q,(q,q)) for q in DECILES))
        _validate_native([correct])
        with self.assertRaisesRegex(ValueError,"nine deciles"):
            _validate_native([Forecast(correct.point,correct.quantiles[1:])])
        with self.assertRaisesRegex(ValueError,"native 0.5 median"):
            _validate_native([Forecast((.500000000001,.5),correct.quantiles)])

    def test_missing_frozen_forecast_fails_without_inference(self):
        with tempfile.TemporaryDirectory() as directory:
            moved=Path(directory)/"cache"
            shutil.copytree(self.cache_root,moved)
            next((moved/"repetition-0/toolkit/cache").glob("*.json")).unlink()
            with self.assertRaisesRegex(FileNotFoundError,"inference is forbidden"):
                score_saved_native_pilot(self.report_path,self.snapshot,output_root=moved)

    def test_cold_output_target_corruption_is_rejected_after_checksum_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            moved=Path(directory)/"cache"
            shutil.copytree(self.cache_root,moved)
            cold=moved/"repetition-0/toolkit/cold.json"
            payload=json.loads(cold.read_text())
            payload["rows"][0]["actual"]+=.25
            cold.write_text(json.dumps(payload,sort_keys=True,separators=(",",":")))
            report=json.loads(self.report_path.read_text())
            report["measurements"][0]["canonical_sha256"]=sha256(cold.read_bytes()).hexdigest()
            report_path=Path(directory)/"report.json"
            report_path.write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError,"target differs"):
                score_saved_native_pilot(report_path,self.snapshot,output_root=moved)


if __name__=="__main__":
    unittest.main()
