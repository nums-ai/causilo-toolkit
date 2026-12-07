"""Exercise capture-to-strict-replay wiring without provider or CUDA work."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from mapie import regression as _regression  # Load SciPy before the isolated CUDA stub.

from tfm_toolkit.tools.decision.regression_prediction_intervals import capture, cohort
from tfm_toolkit.tools.decision.regression_prediction_intervals.source_data import PublishedSource


class CaptureSeparationTests(unittest.TestCase):
    def test_group_and_temporal_proofs_survive_csv_and_strict_replay(self):
        for regime in ("group", "temporal"):
            with self.subTest(regime=regime), TemporaryDirectory() as folder:
                root=Path(folder)
                X=pd.DataFrame({"x":np.arange(400),"group":np.arange(400)//30,
                    "time":pd.date_range("2020-01-01",periods=400,tz="UTC")},index=np.arange(400)*2)
                y=pd.Series(np.sin(np.arange(400))*.1,index=X.index)
                train,test=np.arange(300),np.arange(300,400)
                digest=lambda a:hashlib.sha256(np.asarray(a,dtype="<i8").tobytes()).hexdigest()
                expected=dict(dataset="concrete_compressive_strength",split_id="r0f0",regime=regime,
                    group_on="group" if regime=="group" else "",time_on="time" if regime=="temporal" else "",
                    group_time_on="",train_rows=300,test_rows=100,official_train_sha256=digest(train),
                    official_test_sha256=digest(test),status="not_run",reason="fixture")
                inventory={"seed":42,"splits":[expected]}
                inventory_hash=hashlib.sha256(json.dumps(inventory,sort_keys=True,separators=(',',':')).encode()).hexdigest()
                source=PublishedSource(X,y,{"r0f0":{"train":train,"test":test}},"receipt",{},
                    X.group if regime=="group" else None,X.time if regime=="temporal" else None,regime)
                config=dict(backend="causilo",dataset=expected["dataset"],scope="unit fixture only",seed=42,
                    split_ids=["r0f0"],checkpoint_revision="fixture",latency_split="r0f0",asset_ref="fixture",
                    asset_manifest_sha256="fixture")
                for name,value in (("config.json",config),("inventory.json",inventory)):
                    (root/name).write_text(json.dumps(value))
                fits=[]
                class Frozen:
                    config={"fixture":True}
                    def __init__(self,rows,labels,**kwargs):
                        fits.append(rows.index.copy())
                    def predict(self,rows):
                        return pd.Series(0.,index=rows.index)
                    def native(self,rows):
                        return pd.DataFrame({"lower":-1.,"median":0.,"upper":1.},index=rows.index)
                cuda=SimpleNamespace(is_available=lambda:True,reset_peak_memory_stats=lambda:None,
                    get_device_name=lambda:"fixture",max_memory_allocated=lambda:0,empty_cache=lambda:None)
                def failed_timing(*args):
                    self.assertTrue((root/"out/r0f0/predictions.csv").exists())
                    self.assertEqual(json.loads((root/"out/ledger.json").read_text())["runs"][0]["status"],"ready")
                    raise RuntimeError("fixture serving interruption")
                argv=["capture","--config",str(root/"config.json"),"--inventory",str(root/"inventory.json"),
                    "--data",str(root),"--weights",str(root),"--output",str(root/"out"),
                    "--source-commit","fixture","--request-id","fixture"]
                with patch("sys.argv",argv),patch.dict("sys.modules",{"torch":SimpleNamespace(cuda=cuda)}), \
                     patch.object(capture,"INVENTORY_SHA256",inventory_hash),patch.object(cohort,"INVENTORY_SHA256",inventory_hash), \
                     patch.object(capture,"load_published_source",return_value=source),patch.object(capture,"CausiloCapture",Frozen), \
                     patch.object(capture,"serving_measurements",side_effect=failed_timing), \
                     patch.object(capture,"file_hash",return_value=capture.CHECKPOINT_SHA256),patch.object(capture,"version",return_value="fixture"), \
                     patch.object(capture.os,"sched_getaffinity",return_value={0,1,2,3},create=True), \
                     patch.object(capture.os,"sched_setaffinity",create=True),self.assertRaises(SystemExit) as exit:
                    capture.main()
                self.assertEqual(exit.exception.code,0)
                evaluation=json.loads((root/"out/evaluation.json").read_text())
                attempt=evaluation["attempts"][0]
                self.assertEqual(attempt["status"],"evaluated",attempt)
                self.assertEqual(attempt["provenance_audit"]["row_identity_and_policy"],"verified")
                saved=pd.read_csv(root/"out/r0f0/predictions.csv")
                proper=saved.loc[saved.partition=="proper_train","row_position"].to_numpy(int)
                np.testing.assert_array_equal(fits[0],X.iloc[proper].index)
                self.assertEqual(len(proper),240)
                metadata=json.loads((root/"out/r0f0/metadata.json").read_text())
                self.assertEqual(metadata["serving_status"],"failed")
                self.assertIn("fixture serving interruption",metadata["serving_error"])


if __name__=="__main__":
    unittest.main()
