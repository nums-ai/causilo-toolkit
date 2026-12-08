"""Fresh-interpreter cache replay proof on one tiny persisted model pilot."""

from dataclasses import asdict, replace
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from tfm_toolkit.tools.evaluation.rolling_forecast_backtests import Forecast, ForecastSpec, Observation, Window
from tfm_toolkit.tools.evaluation.rolling_forecast_backtests.model_workload import run_model_workload
from tfm_toolkit.tools.evaluation.rolling_forecast_backtests.verify_saved_pilot import verify_saved_pilot, windows_from_json


def windows():
    return [Window.from_observations(configuration="tiny/D", series_id=str(i), target="target", origin=3,
        timestamps=(4,5), targets=(4.,None),
        observations=[Observation(t,float(i+t),t) for t in range(4)]) for i in range(5)]


def predictor(offset):
    def predict(inputs):
        value=inputs.history[-1].value+offset
        return Forecast((value,value),((.1,(value-1,value-1)),(.5,(value,value)),(.9,(value+1,value+1))))
    return predict


def fingerprint(root):
    return {str(path.relative_to(root)):sha256(path.read_bytes()).hexdigest()
            for path in root.rglob("*") if path.is_file()}


class SavedPilotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary=tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.root=Path(cls.temporary.name)
        cls.pilot=cls.root/"original"
        specs=[(ForecastSpec("fixture:quantile","1","1",json.dumps({"setting":i})),predictor(i)) for i in range(3)]
        changed=(replace(specs[0][0],implementation_revision="2"),predictor(100))
        run_model_workload(windows,lambda:reversed(windows()),forecasts=specs,changed_forecast=changed,
                           output_root=cls.pilot,repetitions=1,warmup=False)
        cls.snapshot=cls.root/"windows.json"
        cls.snapshot.write_text(json.dumps(dict(schema=1,windows=[asdict(window) for window in windows()])))

    def test_cli_runs_in_fresh_interpreter_and_preserves_all_frozen_files(self):
        before=fingerprint(self.pilot)
        output=self.root/"new-process-verification.json"
        command=[sys.executable,"-m","tfm_toolkit.tools.evaluation.rolling_forecast_backtests.verify_saved_pilot",
                 "--report",str(self.pilot/"report.json"),"--windows",str(self.snapshot),"--output",str(output)]
        process=subprocess.run(command,capture_output=True,text=True,timeout=15)
        self.assertEqual(process.returncode,0,process.stderr)
        report=json.loads(output.read_text())
        self.assertNotEqual(report["pid"],os.getpid())
        self.assertEqual(report["parent_pid"],os.getpid())
        self.assertIn("standalone CLI",report["execution_mode"])
        self.assertEqual((report["forecast_calls"],report["cache_hits"]),(0,60))
        self.assertEqual(len(report["checks"]),4)
        self.assertEqual({(item["arm"],item["cache"]) for item in report["checks"]},
            {("toolkit","cache"),("toolkit","interruption-cache"),
             ("artifact_cache","cache"),("artifact_cache","interruption-cache")})
        self.assertEqual(before,fingerprint(self.pilot))

    def test_output_root_remap_and_window_json_roundtrip(self):
        with tempfile.TemporaryDirectory() as directory:
            moved=Path(directory)/"moved"
            shutil.copytree(self.pilot,moved)
            before=fingerprint(moved)
            self.assertEqual(windows_from_json(self.snapshot),windows())
            report=verify_saved_pilot(self.pilot/"report.json",window_factory=lambda:reversed(windows()),output_root=moved)
            self.assertEqual(report["cache_hits"],60)
            self.assertEqual(before,fingerprint(moved))

    def test_missing_forecast_fails_without_creating_replacement(self):
        with tempfile.TemporaryDirectory() as directory:
            moved=Path(directory)/"missing"
            shutil.copytree(self.pilot,moved)
            path=next((moved/"repetition-0/toolkit/interruption-cache").glob("*.json"))
            path.unlink()
            before=fingerprint(moved)
            with self.assertRaisesRegex(AssertionError,"forbidden inference"):
                verify_saved_pilot(self.pilot/"report.json",window_factory=windows,output_root=moved)
            self.assertEqual(before,fingerprint(moved))

    def test_wrong_history_or_scorer_fails_replay_parity(self):
        changed=windows()
        window=changed[0]
        changed[0]=replace(window,inputs=replace(window.inputs,history=(
            replace(window.inputs.history[0],value=999.),)+window.inputs.history[1:]))
        with self.assertRaisesRegex(AssertionError,"forbidden inference"):
            verify_saved_pilot(self.pilot/"report.json",window_factory=lambda:changed)
        with self.assertRaisesRegex(AssertionError,"scores differ"):
            verify_saved_pilot(self.pilot/"report.json",window_factory=windows,scorer=lambda w,p:{"other":1.})

    def test_changed_frozen_cold_rows_are_rejected_by_recorded_checksum(self):
        with tempfile.TemporaryDirectory() as directory:
            moved=Path(directory)/"tampered"
            shutil.copytree(self.pilot,moved)
            path=moved/"repetition-0/toolkit/cold.json"
            payload=json.loads(path.read_text())
            payload["rows"][0]["prediction"]+=1
            path.write_text(json.dumps(payload,sort_keys=True,separators=(",",":")))
            with self.assertRaisesRegex(AssertionError,"checksum"):
                verify_saved_pilot(self.pilot/"report.json",window_factory=windows,output_root=moved)


if __name__=="__main__":
    unittest.main()
