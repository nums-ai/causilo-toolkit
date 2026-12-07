"""Tiny CPU orchestration contracts; no model, network, or GPU execution."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from tfm_toolkit.tools.decision.classification_probability_calibration.pool import (
    capture_command, child_environment, make_tasks, prepare_plan, supervise, task_coverage,
)


class PoolContracts(unittest.TestCase):
    def test_whole_dataset_queue_is_deterministic_and_uses_metadata_only(self):
        expected = {("b", "b/r0f0"), ("a", "a/r0f0"), ("a", "a/r0f1")}
        metadata = {"a": {"num_instances": "10", "num_features": "2"},
                    "b": {"num_instances": "100", "num_features": "3"}}
        tasks = make_tasks(expected, metadata)
        self.assertEqual(tasks, make_tasks(reversed(sorted(expected)), metadata))
        self.assertEqual(len(tasks), 6)
        self.assertEqual(tasks[0]["dataset"], "b")
        self.assertEqual(sum(len(t["splits"]) for t in tasks), 9)
        self.assertEqual({t["backend"] for t in tasks}, {"causilo", "kumo", "tabpfn"})
        self.assertEqual(next(t["splits"] for t in tasks if t["dataset"] == "a"),
                         ["a/r0f0", "a/r0f1"])

    def test_child_command_binds_fixed_budget_without_model_or_score_selection(self):
        config = dict(asset_root="/inputs/data", official_splits="split.csv", metadata="meta.csv",
                      metadata_sha256="hash", metadata_revision="rev", source_commit="a"*40,
                      backends={"kumo": dict(factory="provider:Model", model_options="opts.json",
                                              provenance="prov.json", python="/runtime/python")})
        task = {"backend": "kumo", "dataset": "d", "splits": ["d/r0f0"]}
        argv = capture_command(config, task, "/results/kumo/d", 123)
        self.assertEqual(argv[0], "/runtime/python")
        self.assertIn("--dataset", argv)
        self.assertEqual(argv[argv.index("--cpus")+1], "4")
        self.assertNotIn("--max-splits", argv)
        env = child_environment("GPU-private", [1, 2, 3, 4])
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "GPU-private")
        self.assertEqual(env["OMP_NUM_THREADS"], "4")

    def test_plan_ignores_request_identity_but_freezes_model_provenance(self):
        # Small synthetic strings reproduce manifest cardinality, not benchmark data.
        expected = {(f"d{i}", f"d{i}/r0f{j}") for i in range(98)
                    for j in range(15 if i < 74 else 14)}
        metadata = {f"d{i}": {} for i in range(98)}
        module = "tfm_toolkit.tools.decision.classification_probability_calibration.pool"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            options, provenance = root/"options.json", root/"provenance.json"
            options.write_text('{"mode":"frozen"}')
            provenance.write_text(json.dumps({"model_version": "pinned", "job_id": "old",
                "request_id": "old", "scheduler_job_id": "1", "job_identity_source": "old"}))
            config = dict(official_splits="fixture.csv", metadata="fixture-meta.csv",
                          metadata_sha256="meta-hash", metadata_revision="meta-revision",
                          source_commit="a"*40, backends={b: dict(factory=f"{b}:Model",
                              python="/runtime/python", model_options=str(options),
                              provenance=str(provenance)) for b in ("causilo", "kumo", "tabpfn")})
            with patch(module+".read_official_manifest", return_value=expected), \
                 patch(module+".load_metadata", return_value=metadata):
                first = prepare_plan(config)
                provenance.write_text(json.dumps({"model_version": "pinned", "job_id": "new",
                    "request_id": "new", "scheduler_job_id": "2", "job_identity_source": "new"}))
                self.assertEqual(prepare_plan(config), first)
                provenance.write_text('{"model_version":"CHANGED","job_id":"new"}')
                self.assertNotEqual(prepare_plan(config), first)
                self.assertEqual(len(first["tasks"]), 294)
                self.assertEqual(sum(len(t["splits"]) for t in first["tasks"]), 4338)

    def test_drain_window_reports_unstarted_tasks_without_launch(self):
        task = {"backend": "causilo", "dataset": "d", "splits": ["d/r0f0"]}
        ticks = iter([0, 2, 2, 2])
        with tempfile.TemporaryDirectory() as root:
            report = supervise([task], lambda *a: self.fail("must not launch"), root,
                               ["0"], [[0]], seconds=10, drain=9, clock=lambda: next(ticks))
            self.assertEqual(report["missing_tasks"], ["causilo/d"])
            self.assertFalse(report["full_attempted_coverage"])
            self.assertFalse((Path(root)/".dispatcher-active").exists())

    def test_launch_failure_is_durable_and_not_counted_as_split_attempt(self):
        task = {"backend": "causilo", "dataset": "d", "splits": ["d/r0f0"]}
        with tempfile.TemporaryDirectory() as root:
            cpus = sorted(os.sched_getaffinity(0))[:1] if hasattr(os, "sched_getaffinity") else [0]
            with patch("builtins.print") as output:
                report = supervise([task], lambda *a: ["/nonexistent-calibration-test-command"], root,
                                   ["0"], [cpus], seconds=10, drain=1)
            terminal = json.loads(output.call_args.args[0])
            self.assertEqual(terminal["task"], "causilo/d")
            self.assertEqual(terminal["state"], "launch_failed")
            self.assertEqual(output.call_args.kwargs, {"flush": True})
            receipt = json.loads((Path(root)/"receipts/causilo--d.json").read_text())
            self.assertEqual(receipt["state"], "launch_failed")
            self.assertEqual(report["incomplete_tasks"], ["causilo/d"])
            self.assertFalse(report["full_attempted_coverage"])

    def test_distinct_capture_roots_and_previous_receipts_survive_resume(self):
        tasks = [{"backend": "causilo", "dataset": d, "splits": [f"{d}/r0f0"]} for d in ("a", "b", "c")]
        # The child holds a per-GPU exclusive marker. A second simultaneous child
        # on that GPU would fail rather than merely mirroring scheduling logic.
        script = """import json,os,pathlib,sys,time
out=pathlib.Path(sys.argv[1]); root=pathlib.Path(sys.argv[2]); dataset=sys.argv[3]
lock=root/('device-'+os.environ['CUDA_VISIBLE_DEVICES']); lock.mkdir()
try:
 time.sleep(.02)
 out.mkdir(parents=True,exist_ok=True)
 path=out/'record-index.json'
 if not path.exists(): path.write_text(json.dumps({'records':[{'backend':'causilo','dataset':dataset,'split_id':dataset+'/r0f0'}]}))
finally: lock.rmdir()
"""
        cpus = sorted(os.sched_getaffinity(0))[:2] if hasattr(os, "sched_getaffinity") else [0, 1]
        if len(cpus) < 2:
            self.skipTest("Two tiny child affinities unavailable")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            command = lambda task, out, left: [sys.executable, "-c", script, str(out), str(root), task["dataset"]]
            first = supervise(tasks, command, root, ["0", "1"], [[cpus[0]], [cpus[1]]], seconds=5, drain=1)
            self.assertTrue(first["full_attempted_coverage"])
            index = root/"capture/causilo/a/attempt-0001/record-index.json"
            original = index.read_bytes()
            second = supervise(tasks, command, root, ["0", "1"], [[cpus[0]], [cpus[1]]], seconds=5, drain=1)
            self.assertTrue(second["full_attempted_coverage"])
            self.assertEqual(index.read_bytes(), original)
            receipt = json.loads((root/"receipts/causilo--a.json").read_text())
            self.assertEqual(receipt["previous"]["state"], "attempted")
            self.assertEqual(len(receipt["coverage"]["index_sha256"]), 64)

    def test_conflicting_cpu_affinity_and_external_index_identity_rejected(self):
        task = {"backend": "causilo", "dataset": "d", "splits": ["d/r0f0"]}
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaisesRegex(ValueError, "disjoint"):
                supervise([task], None, root, ["0", "1"], [[0], [0]])
            Path(root,"record-index.json").write_text(json.dumps({"records": [
                {"backend": "kumo", "dataset": "d", "split_id": "d/r0f0"}]}))
            with self.assertRaisesRegex(ValueError, "unexpected"):
                task_coverage(root, task)

    def test_deadline_terminates_owned_child_and_retains_interruption_receipt(self):
        cpus = sorted(os.sched_getaffinity(0))[:1] if hasattr(os, "sched_getaffinity") else [0]
        task = {"backend": "causilo", "dataset": "d", "splits": ["d/r0f0"]}
        with tempfile.TemporaryDirectory() as directory:
            report = supervise([task], lambda *a: [sys.executable, "-c", "import time; time.sleep(30)"],
                               directory, ["0"], [cpus], seconds=.15, drain=.05)
            receipt = json.loads((Path(directory)/"receipts/causilo--d.json").read_text())
            self.assertEqual(receipt["state"], "interrupted")
            self.assertLess(receipt["exit_code"], 0)
            self.assertFalse(report["full_attempted_coverage"])
            self.assertEqual(report["incomplete_tasks"], ["causilo/d"])


if __name__ == "__main__":
    unittest.main()
