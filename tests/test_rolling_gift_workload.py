"""Tiny CPU-only contract; execute in an explicitly bounded remote CPU scope.

One real subprocess sequence exercises three arms, SIGKILL and provider-free
restart/replay. No vendor runtime, checkpoint, Hub dataset or GPU is used.
"""

from copy import deepcopy
import json
from pathlib import Path
import signal
import tempfile
import unittest
from unittest.mock import patch

from tfm_toolkit.tools.evaluation.rolling_forecast_backtests.studio import gift_workload as workload


def options(path):
    payload=dict(schema=1,configuration="fixture/D/short",frequency="D",horizon=2,windows=2,
        series=[dict(item_id=name,start="2020-01-01",target=[None if i==length-1 else float((i%5)+1)
                                                          for i in range(length)])
                for name,length in (("B",14),("A",16))])
    path.write_text(json.dumps(payload))
    return dict(backend="fixture",fixture_contract=str(path),configuration=payload["configuration"],
        device="cpu",seed=42,source_sha=workload._git_head() or "0"*40,
        row_budgets=[4,8,16],changed_budget=24,max_context_rows=4096,cpu_threads=1,batch_series=1,
        checkpoint_path=None,dependency_manifest=None,dependency_root=None,gift_checkout=None,
        data_root=None,data_revision=None,data_manifest=None)


class GiftWorkloadTests(unittest.TestCase):
    def test_real_child_sigkill_restart_official_scores_and_clean_cpu_replay(self):
        with tempfile.TemporaryDirectory() as directory:
            base=Path(directory)
            configured=options(base/"fixture.json")
            root=base/"pilot"
            report=workload.run_gift_workload(configured,root,repetitions=1,worker_timeout=60)
            self.assertEqual(report["status"],"complete")
            self.assertEqual(report["source_kind"],"synthetic_contract")
            self.assertFalse(report["global97_qualified"])
            self.assertTrue(report["clean_cpu_cache_replay_verified"])
            self.assertEqual((report["stage"]["count"],report["stop_after"]),(4,4))
            self.assertEqual(len(report["workers"]),11)
            crashes=[item for item in report["workers"] if item["receipt"]["mode"]=="crash"]
            self.assertEqual(len(crashes),3)
            for item in crashes:
                self.assertEqual(item["returncode"],-signal.SIGKILL)
                self.assertEqual(item["receipt"]["status"],"sigkill_armed")
                crash=item["receipt"]["crash_receipt"]
                self.assertEqual((crash["completed"],crash["forecast_calls"],crash["cache_hits"]),(4,4,0))
                self.assertIn("SIGKILL",crash["death_mechanism"])
            self.assertEqual(report["accounting"]["workflow_forecast_calls"],120)
            self.assertEqual(report["accounting"]["synthetic_warmup_forecast_calls"],36)
            for item in report["workers"]:
                receipt=item["receipt"]
                if receipt["mode"]=="verify":
                    self.assertEqual(receipt["warmups"],[])
                    self.assertFalse(receipt["hardware"]["vendor_inference"])
                    for result in receipt["results"].values():
                        self.assertEqual((result["counts"]["forecast_calls"],result["counts"]["cache_hits"]),(0,12))
                        self.assertEqual(result["output_scores"]["populations"],dict(windows=4,valid_targets=6,missing_targets=2))
                elif receipt["mode"]!="crash":
                    self.assertEqual(receipt["warmup_forecast_calls"],4)
                for result in receipt.get("results",{}).values():
                    self.assertIsNotNone(result["output_scores"])
                    self.assertEqual(result["counts"]["future_exposure_count"],0)
                    self.assertGreaterEqual(result["elapsed_seconds"],result["aggregate_scoring_seconds"])
                    self.assertIn("scenario_memory",result)
            self.assertEqual(len(report["full_workload"]["per_repetition"]),3)
            for full in report["full_workload"]["per_repetition"]:
                measured=[row for row in report["results"] if row["arm"]==full["arm"]
                    and row["mode"]!="verify" and row["scenario"] in (*workload.REGULAR,"interruption_total")]
                self.assertEqual(full["measured_workflow_seconds"],sum(row["elapsed_seconds"] for row in measured))
                self.assertEqual(report["full_workload"]["median_measured_seconds"][full["arm"]],full["measured_workflow_seconds"])
                self.assertGreaterEqual(full["inclusive_child_wall_seconds"],full["synthetic_warmup_seconds"])
            # A second standalone CPU verifier uses only sealed processed source/cache artifacts.
            verification=next(item for item in report["workers"] if item["receipt"]["mode"]=="verify")
            job=json.loads((root/verification["job"]).read_text())
            job["output_parent"]="extra-cpu-replay"
            job["report_path"]="extra-cpu-replay/report.json"
            job_path=root/"extra-verifier-job.json"
            workload._write(job_path,job)
            returncode,_=workload._launch(job_path,root/"extra-cpu-replay.log",60)
            self.assertEqual(returncode,0)
            replay=json.loads((root/job["report_path"]).read_text())
            self.assertEqual(replay["status"],"complete")
            with self.assertRaises(FileExistsError):
                workload.run_gift_workload(configured,root,repetitions=1,worker_timeout=60)

    def test_failed_worker_preserves_staging_job_log_and_report(self):
        with tempfile.TemporaryDirectory() as directory:
            base=Path(directory)
            configured=options(base/"fixture.json")
            root=base/"failed"
            def failed(job_path,log_path,timeout):
                Path(log_path).write_text("fixture worker rejection; no child launched\n")
                return 3,.01
            with patch.object(workload,"_launch",side_effect=failed):
                with self.assertRaisesRegex(RuntimeError,"worker failed"):
                    workload.run_gift_workload(configured,root,repetitions=1,worker_timeout=60)
            report=json.loads((root/"report.json").read_text())
            self.assertEqual(report["status"],"failed")
            self.assertEqual(report["workers"][0]["returncode"],3)
            self.assertTrue((root/"stage.json").exists())
            self.assertTrue((root/report["workers"][0]["job"]).exists())
            self.assertTrue((root/report["workers"][0]["log"]).exists())

    def test_fixture_gpu_and_invalid_profile_inputs_fail_explicitly(self):
        with tempfile.TemporaryDirectory() as directory:
            base=Path(directory)
            configured=options(base/"fixture.json")
            gpu=deepcopy(configured)
            gpu["device"]="cuda"
            with self.assertRaisesRegex(ValueError,"CPU-only"):
                workload.run_gift_workload(gpu,base/"gpu",repetitions=1,worker_timeout=60)
            for field,value in (("row_budgets",[4,4,16]),("changed_budget",4),("seed",-1),("cpu_threads",0)):
                changed=deepcopy(configured)
                changed[field]=value
                with self.subTest(field=field),self.assertRaises(ValueError):
                    workload.run_gift_workload(changed,base/field,repetitions=1,worker_timeout=60)

    def test_managed_snapshot_without_git_retains_explicit_source_identity(self):
        with patch.object(workload,"_git_head",return_value=None):
            identity=workload._code_identity("a"*40)
        self.assertEqual(identity["submitted_git_sha"],"a"*40)
        self.assertFalse(identity["checkout_head_verified"])
        self.assertEqual(len(identity["worker_module_sha256"]),64)
        with self.assertRaisesRegex(ValueError,"40-hex"):
            workload._code_identity("not-a-revision")


if __name__=="__main__":
    unittest.main()
