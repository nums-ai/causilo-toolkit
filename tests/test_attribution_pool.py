"""Bounded scheduling contracts; no GPU, model, subprocess or dataset execution."""

import importlib
import json
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from tfm_toolkit.tools.interpretation.per_prediction_feature_attribution import pool_benchmark as pool


class PoolTests(unittest.TestCase):
    def test_import_does_not_require_torch(self):
        with patch.dict(sys.modules, {"torch": None}):
            importlib.reload(pool)

    def test_gpu_visibility_and_cpu_bounds(self):
        inventory = "\n".join(f"GPU-{i:08x}-0000-0000-0000-000000000000" for i in range(8))
        query = Mock(return_value=inventory)
        self.assertEqual(pool.allocated_gpus({}, query), inventory.splitlines())
        visible = ",".join(str(i) for i in reversed(range(8)))
        self.assertEqual(pool.allocated_gpus({"CUDA_VISIBLE_DEVICES": visible}, query), inventory.splitlines()[::-1])
        for visible in ("", "0,1", ",".join(["GPU-00000000"] * 8), "MIG-GPU-0"):
            with self.subTest(visible=visible), self.assertRaises(ValueError):
                pool.allocated_gpus({"CUDA_VISIBLE_DEVICES": visible}, query)
        partitions = pool.cpu_partitions(range(8, 48))
        self.assertEqual([len(p) for p in partitions], [4] * 8)
        self.assertEqual(len(set(sum(partitions, []))), 32)
        with self.assertRaises(ValueError):
            pool.cpu_partitions(range(31))

    def args(self):
        return SimpleNamespace(backend="causilo", queries=32, repeats=20, batch_size=256,
            backend_options='{"native_batch_rows":256}', regression_options="{}", classification_options="{}",
            commit="a" * 40, source_sha256="b" * 64, execution_id="c" * 32, manifest="pinned.csv",
            wall_seconds=100, dataset_timeout_seconds=10)

    def test_child_preserves_full_contract_and_exact_source_identity(self):
        command = pool.child_command(self.args(), {"dataset_name": "data set"}, Path("shard"), Path("cache"))
        self.assertEqual(command[:3], [sys.executable, "-m", pool.CHILD_MODULE])
        for flag, value in (("--dataset", "data set"), ("--queries", "32"), ("--repeats", "20"),
                ("--batch-size", "256"), ("--commit", "a" * 40), ("--source-sha256", "b" * 64),
                ("--execution-target", "pool"), ("--execution-id", "c" * 32),
                ("--backend-options", '{"native_batch_rows":256}'), ("--manifest", "pinned.csv")):
            self.assertEqual(command[command.index(flag) + 1], value)

    def test_phase_flags_are_independent_and_default_timing_contract_is_preserved(self):
        for oracle_only in (False, True):
            for exact_only in (False, True):
                args = self.args()
                args.oracle_only, args.exact_only = oracle_only, exact_only
                command = pool.child_command(args, {"dataset_name": "tiny"}, Path("shard"), Path("cache"))
                phase = pool.requested_phase(args)
                self.assertEqual("--oracle-only" in command, oracle_only)
                self.assertNotIn("--exact-only", command)
                self.assertEqual(phase["warm_timings_requested"], not oracle_only)
                self.assertEqual(phase["dataset_selection"], "exact18" if exact_only else "all51")
                self.assertEqual(phase["scope"], "partial_requested_phase" if oracle_only or exact_only else "all51_requested")
                self.assertEqual(command[command.index("--queries") + 1], "32")
                self.assertEqual(command[command.index("--repeats") + 1], "20")

    def test_fresh_bootstrap_sets_affinity_and_restores_mask_before_exec(self):
        child = [sys.executable, "-m", pool.CHILD_MODULE, "--backend", "causilo"]
        command = pool.worker_bootstrap(child, [8, 9, 10, 11], {signal.SIGTERM})
        self.assertEqual(command[:4], [sys.executable, "-S", "-c", pool.WORKER_BOOTSTRAP])
        self.assertEqual(json.loads(command[4]), [8, 9, 10, 11])
        self.assertEqual(json.loads(command[5]), [int(signal.SIGTERM)])
        self.assertEqual(command[6:], child)
        calls = Mock()
        with patch.object(pool.os, "sched_setaffinity", calls.affinity, create=True), \
                patch.object(pool.signal, "pthread_sigmask", calls.mask), \
                patch.object(pool.os, "execvpe", calls.exec), \
                patch.object(sys, "argv", ["-c", *command[4:]]):
            exec(pool.WORKER_BOOTSTRAP, {})
        self.assertEqual([call[0] for call in calls.mock_calls], ["affinity", "mask", "exec"])
        calls.affinity.assert_called_once_with(0, [8, 9, 10, 11])
        calls.mask.assert_called_once_with(signal.SIG_SETMASK, [int(signal.SIGTERM)])
        calls.exec.assert_called_once_with(child[0], child, pool.os.environ)

    def payload(self, output, count=1):
        rows = [{"dataset_name": f"data{i}", "task_id_str": str(i), "num_features": "3"} for i in range(count)]
        records = [{"dataset": row["dataset_name"], "status": "not_run",
                    "shard": str(output / f"shard{i}.json"), "log": str(output / f"log{i}.txt")}
                   for i, row in enumerate(rows)]
        return rows, {"datasets": records}

    def test_all51_remain_visible_and_child_failure_does_not_stop_later_datasets(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            rows, payload = self.payload(output, 51)
            children = []
            def launch(command, **kwargs):
                self.assertTrue(kwargs["start_new_session"])
                self.assertNotIn("preexec_fn", kwargs)
                self.assertEqual(command[:4], [sys.executable, "-S", "-c", pool.WORKER_BOOTSTRAP])
                self.assertEqual(len(json.loads(command[4])), 4)
                self.assertIsInstance(json.loads(command[5]), list)
                self.assertEqual(kwargs["env"]["OMP_NUM_THREADS"], "4")
                self.assertEqual(kwargs["env"]["OPENBLAS_NUM_THREADS"], "4")
                self.assertIn(kwargs["env"]["CUDA_VISIBLE_DEVICES"], [f"GPU-{i}" for i in range(8)])
                shard = Path(command[command.index("--output") + 1])
                dataset = command[command.index("--dataset") + 1]
                shard.write_text(json.dumps({"coverage": [{"dataset": dataset, "status": "completed", "queries_completed": 32}]}))
                process = Mock(pid=1000 + len(children))
                process.poll.return_value = 1 if not children else 0
                children.append(process)
                return process
            with patch.object(pool.subprocess, "Popen", side_effect=launch), \
                    patch.object(pool, "physical_rss", return_value=1024), patch.object(pool, "sleep"):
                success = pool.run(self.args(), rows, [f"GPU-{i}" for i in range(8)],
                                   pool.cpu_partitions(range(32)), output, payload)
            self.assertFalse(success)
            self.assertEqual(len(children), 51)
            self.assertEqual(payload["datasets"][0]["status"], "failed")
            self.assertTrue(all(r["status"] == "completed" for r in payload["datasets"][1:]))
            saved = json.loads((output / "pool-plan.json").read_text())
            self.assertEqual(len(saved["datasets"]), 51)
            self.assertEqual(saved["status"], "incomplete")
            self.assertFalse((output / "pool-plan.json.tmp").exists())

    def test_exact_audits_run_first_without_dropping_full_width_cells(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            rows, payload = self.payload(output, 3)
            payload["datasets"][1]["exact_audit"] = True
            payload["datasets"][0]["exact_audit"] = False
            payload["datasets"][2]["exact_audit"] = True
            args = self.args(); args.wall_seconds = 1
            with patch.object(pool, "monotonic", side_effect=[0, 0, 5, 5, 5]), \
                    patch.object(pool.subprocess, "Popen"):
                pool.run(args, rows, [f"GPU-{i}" for i in range(8)],
                         pool.cpu_partitions(range(32)), output, payload)
            self.assertEqual(payload["execution_order"], ["data1", "data2", "data0"])
            self.assertEqual([r["dataset"] for r in payload["datasets"]], ["data0", "data1", "data2"])

    def test_exact_oracle_phase_retains51_cells_but_only_launches18_and_never_claims_full_scope(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            rows, _ = self.payload(output, 51)
            for i, row in enumerate(rows):
                row["num_features"] = "5" if i < 18 else "20"
            args = self.args(); args.oracle_only = args.exact_only = True
            payload = {"datasets": pool.dataset_plan(args, rows, output)}
            (output / "logs").mkdir(); (output / "shards").mkdir()
            children = []
            def launch(command, **kwargs):
                self.assertIn("--oracle-only", command)
                dataset = command[command.index("--dataset") + 1]
                Path(command[command.index("--output") + 1]).write_text(json.dumps({
                    "scope": "oracle_collection", "config": {"oracle_only": True}, "records": [],
                    "coverage": [{"dataset": dataset, "status": "completed", "queries_completed": 32}]}))
                child = Mock(pid=1000 + len(children)); child.poll.return_value = 0
                children.append(child)
                return child
            with patch.object(pool.subprocess, "Popen", side_effect=launch), \
                    patch.object(pool, "physical_rss", return_value=0), patch.object(pool, "sleep"):
                success = pool.run(args, rows, [f"GPU-{i}" for i in range(8)],
                                   pool.cpu_partitions(range(32)), output, payload)
            self.assertTrue(success)
            self.assertEqual(len(children), 18)
            self.assertEqual(len(payload["datasets"]), 51)
            self.assertEqual(payload["execution_order"], [f"data{i}" for i in range(18)])
            self.assertTrue(all(r["status"] == "not_selected" for r in payload["datasets"][18:]))
            self.assertEqual(payload["status"], "complete_requested_phase")
            self.assertEqual(payload["scope"], "partial_requested_phase")
            self.assertEqual(payload["phase"], "oracle_collection")
            self.assertFalse(payload["warm_timings_requested"])

    def test_oracle_receipt_cannot_be_reused_as_timing_completion_or_contain_timings(self):
        with tempfile.TemporaryDirectory() as directory:
            shard = Path(directory) / "oracle.json"
            record = {"dataset": "tiny", "shard": str(shard)}
            payload = {"scope": "oracle_collection", "config": {"oracle_only": True}, "records": [],
                       "coverage": [{"dataset": "tiny", "status": "completed", "queries_completed": 32}]}
            shard.write_text(json.dumps(payload))
            self.assertEqual(pool.result_status(record, 0, 32, oracle_only=True), ("completed", None))
            self.assertEqual(pool.result_status(record, 0, 32)[0], "invalid_result")
            for changed in ({"scope": "pilot"}, {"config": {"oracle_only": False}},
                            {"config": None}, {"records": [{"elapsed_ms": 1.}]}):
                shard.write_text(json.dumps({**payload, **changed}))
                self.assertEqual(pool.result_status(record, 0, 32, oracle_only=True)[0], "invalid_result")

    def test_rss_guard_only_terminates_the_owned_child(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            rows, payload = self.payload(output)
            process = Mock(pid=1234)
            process.poll.return_value = None
            def terminate(child):
                self.assertTrue(child.owned_session)
                self.assertIs(child.process, process)
                process.poll.return_value = -signal.SIGTERM
            with patch.object(pool.subprocess, "Popen", return_value=process), \
                    patch.object(pool, "physical_rss", return_value=pool.RSS_BYTES + 1), \
                    patch.object(pool, "terminate_owned", side_effect=terminate) as stop:
                success = pool.run(self.args(), rows, [f"GPU-{i}" for i in range(8)],
                                   pool.cpu_partitions(range(32)), output, payload)
            self.assertFalse(success)
            stop.assert_called_once()
            self.assertEqual(payload["datasets"][0]["status"], "rss_limit")

    def test_wall_limit_preserves_unstarted_cells_without_launch(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            rows, payload = self.payload(output, 51)
            args = self.args(); args.wall_seconds = 1
            with patch.object(pool, "monotonic", side_effect=[0, 0, 5, 5, 5]), \
                    patch.object(pool.subprocess, "Popen") as launch:
                success = pool.run(args, rows, [f"GPU-{i}" for i in range(8)],
                                   pool.cpu_partitions(range(32)), output, payload)
            self.assertFalse(success)
            launch.assert_not_called()
            self.assertTrue(all(r["status"] == "not_run_wall_limit" for r in payload["datasets"]))

    def test_cleanup_escalates_only_owned_new_session(self):
        process = Mock(pid=1234)
        process.wait.side_effect = [subprocess.TimeoutExpired("owned", 5), 0]
        process.poll.return_value = -signal.SIGKILL
        child = pool.Running(process, Mock(), {}, 0, True)
        with patch.object(pool.os, "killpg") as kill:
            pool.terminate_owned(child)
        self.assertEqual(kill.call_args_list[0].args, (1234, signal.SIGTERM))
        self.assertEqual(kill.call_args_list[1].args, (1234, signal.SIGKILL))
        child.owned_session = False
        with patch.object(pool.os, "killpg") as kill, self.assertRaises(ValueError):
            pool.terminate_owned(child)
        kill.assert_not_called()

    def test_parent_cleanup_attempts_every_owned_child_when_one_cleanup_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            rows, payload = self.payload(output, 2)
            children = [Mock(pid=1200), Mock(pid=1201)]
            for child in children:
                child.poll.return_value = None
            stopped = []
            def terminate(child):
                stopped.append(child.process.pid)
                if child.process.pid == 1200:
                    raise RuntimeError("simulated uninterruptible owned child")
                child.process.poll.return_value = -signal.SIGTERM
            with patch.object(pool.subprocess, "Popen", side_effect=children), \
                    patch.object(pool, "physical_rss", side_effect=RuntimeError("watchdog unavailable")), \
                    patch.object(pool, "terminate_owned", side_effect=terminate):
                with self.assertRaisesRegex(RuntimeError, "cleanup failed"):
                    pool.run(self.args(), rows, [f"GPU-{i}" for i in range(8)],
                             pool.cpu_partitions(range(32)), output, payload)
            self.assertEqual(stopped, [1200, 1201])
            self.assertEqual(payload["datasets"][0]["status"], "cleanup_failed")
            self.assertEqual(payload["datasets"][1]["status"], "parent_interrupted")
            self.assertIn("1200", payload["cleanup_errors"][0])

    def test_invalid_limits_stop_before_source_or_execution_access(self):
        for option, value in (("--wall-seconds", "14101"), ("--dataset-timeout-seconds", "3601"),
                              ("--batch-size", "0"), ("--queries", "33")):
            argv = ["pool", "--backend", "causilo", "--commit", "a" * 40,
                    "--source-sha256", "b" * 64, "--execution-id", "c" * 32,
                    "--output-directory", "unused", option, value]
            with self.subTest(option=option), patch.object(sys, "argv", argv), \
                    patch.object(pool, "verify_source") as verify, patch("sys.stderr"):
                with self.assertRaises(SystemExit) as error:
                    pool.main()
                self.assertEqual(error.exception.code, 2)
                verify.assert_not_called()

    def test_exit_zero_is_insufficient_without_valid_completed_shard(self):
        with tempfile.TemporaryDirectory() as directory:
            record = {"dataset": "tiny", "shard": str(Path(directory) / "missing.json")}
            self.assertEqual(pool.result_status(record, 0, 32)[0], "invalid_result")
            Path(record["shard"]).write_text(json.dumps({"coverage": [
                {"dataset": "tiny", "status": "failed", "reason": "model capacity", "queries_completed": 0}]}))
            self.assertEqual(pool.result_status(record, 0, 32), ("failed_or_incomplete", "model capacity"))


if __name__ == "__main__":
    unittest.main()
