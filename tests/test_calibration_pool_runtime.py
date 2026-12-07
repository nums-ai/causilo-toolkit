"""Small private-runtime, continuation and command contracts; no GPU/model IO."""
import copy
from contextlib import redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import subprocess
import sys
import threading
import time
import unittest
from unittest.mock import patch

from tfm_toolkit.tools.decision.classification_probability_calibration import pool_runtime as runtime


class PoolRuntimeContracts(unittest.TestCase):
    def test_three_backend_modes_use_stable_local_paths_and_fixed_seeds(self):
        root = Path("/results/calibration-pool")
        specs = runtime.backend_specs(root, Path("/inputs/causilo-weights/data/classifier/model.safetensors"))
        self.assertEqual(set(specs), {"causilo", "kumo", "tabpfn"})
        causilo = specs["causilo"]["options"]
        self.assertEqual((causilo["mode"], causilo["n_estimators"], causilo["random_state"], causilo["use_kv_cache"]),
                         ("light", 1, 19, False))
        kumo = specs["kumo"]["options"]
        self.assertEqual((kumo["num_estimators"], kumo["estimator_batch_size"], kumo["seed"], kumo["reuse_model"]), (8, 1, 42, True))
        tabpfn = specs["tabpfn"]["options"]
        self.assertEqual((tabpfn["n_estimators"], tabpfn["random_state"], tabpfn["fit_mode"]), (8, 42, "fit_with_cache"))
        self.assertEqual(Path(tabpfn["checkpoint_path"]).name, "tabpfn-v3.5-20260909.safetensors")
        self.assertEqual(tabpfn["checkpoint_sha256"], "ece4d67eadfea42eb0e610df5189bea60cb7f31073d81e9c7a019b76eacf0be3")
        self.assertIn("auto-scale disabled", specs["tabpfn"]["execution_mode"])
        config = runtime.pool_config(root, "a"*40, "/registered/python")
        self.assertEqual(config["source_commit"], "a"*40)
        for backend, entry in config["backends"].items():
            self.assertEqual(entry["python"], "/registered/python")
            self.assertTrue(entry["provenance"].startswith("/results/calibration-pool/configs/"))
            self.assertNotIn("request", entry["model_options"])

    def test_sdk_and_external_lock_installs_are_private_no_deps_and_hash_required(self):
        root = Path("/results/calibration-pool")
        specs = runtime.artifact_specs(root)
        requirements = runtime.sdk_requirements(specs)
        self.assertEqual(len(requirements.strip().splitlines()), 3)
        for key in ("causilo_sdk", "kumo_sdk", "tabpfn_sdk"):
            self.assertIn("--hash=sha256:"+specs[key][2], requirements)
            self.assertIn(specs[key][1].as_uri(), requirements)
        for command in runtime.install_commands("/registered/python", root):
            self.assertIn("--no-deps", command)
            self.assertIn("--require-hashes", command)
            self.assertEqual(command[command.index("--target")+1], "/results/calibration-pool/runtime/site-packages")
        self.assertEqual(runtime.TABPFN_LOCK_SHA256, "3029a8a615504b5712681a72d82f48c72d5eafa9c736386affbd328e3ecf4882")
        self.assertIn("6350f5898357a8a11127cc8bd464f799b9848a32", runtime.TABPFN_LOCK_URL)
        self.assertFalse(any("regressor" in spec[0] for spec in specs.values()))

    def test_request_identity_does_not_change_frozen_model_configuration(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"provenance.json"
            first = {"model_version": "pinned", "device": "measured GPU", "seed": 19,
                     "request_id": "a"*32, "job_id": "request:"+"a"*32}
            second = {**first, "request_id": "b"*32, "job_id": "request:"+"b"*32}
            runtime.write_config(path, first, runtime_identity=True)
            runtime.write_config(path, second, runtime_identity=True)
            self.assertEqual(json.loads(path.read_text()), second)
            with self.assertRaisesRegex(ValueError, "Frozen runtime/model"):
                runtime.write_config(path, {**second, "seed": 42}, runtime_identity=True)
            self.assertEqual(json.loads(path.read_text()), second)

    def test_dispatch_receives_remaining_original_budget_instead_of_new_eight_hours(self):
        root = Path("/results/calibration-pool")
        command = runtime.dispatch_command("/registered/python", root, 28800, now=1200)
        self.assertEqual(command[command.index("--seconds")+1], "20340")
        self.assertEqual(1200+int(command[command.index("--seconds")+1])+runtime.FINALIZE_SECONDS,
                         28800-runtime.CPU_REPLAY_RESERVE_SECONDS)
        self.assertIn("--plan", command)
        self.assertEqual(command[command.index("--output")+1], "/results/calibration-pool/sweep")
        self.assertIsNone(runtime.dispatch_command("/registered/python", root, 28800, now=28000))
        self.assertIsNone(runtime.dispatch_command("/registered/python", root, 28800, now=20640))

    def test_cpu_replay_uses_same_request_private_inputs_and_remaining_original_deadline(self):
        root = Path("/results/calibration-pool")
        command = runtime.cpu_replay_command("/registered/python", root, "c"*40, "a"*32, 28800, now=21600)
        self.assertIn(runtime.BASE+"pool_cpu_replay", command)
        self.assertEqual(command[command.index("--seconds")+1], "7140")
        self.assertEqual(command[command.index("--sweep-root")+1], "/results/calibration-pool/sweep")
        self.assertEqual(command[command.index("--output")+1], "/results/calibration-pool/evaluation/requests/"+"a"*32)
        self.assertEqual(command[command.index("--source-commit")+1], "c"*40)
        self.assertEqual(command[command.index("--request-id")+1], "a"*32)
        self.assertIsNone(runtime.cpu_replay_command("/registered/python", root, "c"*40, "a"*32, 28800, now=28740))

    def test_cpu_actual_criterion_is_bound_and_capture_incompleteness_is_preserved(self):
        base_receipt = {"source_commit": "c"*40, "request_id": "a"*32, "capture_complete": True}
        summary = {"schema_version": 1, "source_commit": "c"*40, "request_id": "a"*32,
                   "criterion_status": "not_met", "replay_complete": True, "continuation_required": False,
                   "backends": {backend: {} for backend in runtime.BACKENDS}}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"combined-summary.json"
            path.write_text(json.dumps(summary))
            receipt = dict(base_receipt)
            runtime.record_cpu_summary(receipt, path)
            self.assertEqual(receipt["criterion_status"], "not_met")
            self.assertEqual(receipt["status"], "benchmark_complete")
            self.assertFalse(receipt["continuation_required"])
            incomplete = {**base_receipt, "capture_complete": False}
            runtime.record_cpu_summary(incomplete, path)
            self.assertEqual(incomplete["status"], "needs_continuation")
            self.assertEqual(incomplete["criterion_status"], "not_met")
            summary.update(criterion_status="unverified", replay_complete=False, continuation_required=True)
            path.write_text(json.dumps(summary))
            runtime.record_cpu_summary(receipt, path)
            self.assertEqual(receipt["status"], "needs_continuation")
            self.assertEqual(receipt["criterion_status"], "unverified")
            summary["request_id"] = "b"*32
            path.write_text(json.dumps(summary))
            with self.assertRaisesRegex(ValueError, "bind to this source commit and request"):
                runtime.record_cpu_summary(receipt, path)

    def test_pilot_commands_keep_source_verification_and_canonical_label_budgets(self):
        config = runtime.pool_config(Path("/results/calibration-pool"), "c"*40, "/registered/python")
        for backend in runtime.BACKENDS:
            capture, evaluate = runtime.smoke_commands(config, backend, Path("/results/pilot")/backend)
            for command in (capture, evaluate):
                for option in ("--asset-root", "--official-splits", "--metadata", "--metadata-sha256", "--metadata-revision"):
                    self.assertIn(option, command)
                self.assertEqual(command[command.index("--seed")+1], "19")
                self.assertEqual(command[command.index("--source-commit")+1], "c"*40)
            self.assertEqual(capture[capture.index("--dataset")+1], "churn")
            self.assertEqual(capture[capture.index("--max-splits")+1], "1")
            self.assertEqual(capture[capture.index("--cpus")+1], "4")
            self.assertIn("--capture-dir", evaluate)

    def test_verified_runtime_downloads_are_reused_but_mutation_cannot_be_silently_repaired(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory)/"dependency.py"
            payload = b"fixture"
            target.write_bytes(payload)
            spec = ("https://fixture", target, hashlib.sha256(payload).hexdigest(), 100)
            with patch(runtime.__name__+".download", side_effect=AssertionError("must reuse verified content")):
                result = runtime.ensure_download(spec, deadline=10, request_id="a"*32)
                self.assertTrue(result["reused"])
                target.write_bytes(b"tampered")
                with self.assertRaisesRegex(ValueError, "Previously retained runtime dependency changed"):
                    runtime.ensure_download(spec, deadline=10, request_id="b"*32)
            self.assertEqual(target.read_bytes(), b"tampered")

    def test_environment_and_launcher_keep_one_bounded_allocation(self):
        environment = runtime.runtime_environment(Path("/workspace"), Path("/results/calibration-pool"), "a"*32, {})
        self.assertEqual(environment["NUMS_REQUEST_ID"], "a"*32)
        self.assertIn("/results/calibration-pool/runtime/site-packages", environment["PYTHONPATH"])
        self.assertNotIn(".venv", environment["PYTHONPATH"])
        self.assertEqual(environment["OMP_NUM_THREADS"], "4")
        launcher = Path(runtime.__file__).with_suffix(".sh").read_text()
        self.assertIn("--kill-after=30s 28770s", launcher)
        self.assertIn("TFM_CALIBRATION_POOL_STARTED_MONOTONIC", launcher)
        compile(runtime.PROBE, "<runtime-probe>", "exec")

    def test_pilot_method_failure_blocks_sweep_even_with_a_successful_model_capture(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/"capture").mkdir()
            (root/"evaluation").mkdir()
            (root/"capture/capture-config.json").write_text(json.dumps({"factory_source_sha256": "f"*64}))
            (root/"capture/record-index.json").write_text(json.dumps({"records": [
                {"backend": "tabpfn", "dataset": "churn", "split_id": "churn/r0f0"}]}))
            summary = {"backends": {"tabpfn": {"successful_splits_by_budget": {"128": 1, "512": 1, "full": 1},
                       "official_partitions_verified": True, "source_regimes_and_calibration_boundaries_verified": True,
                       "all_methods_completed": False}}}
            (root/"evaluation/summary.json").write_text(json.dumps(summary))
            (root/"evaluation/failures.json").write_text("[]")
            with self.assertRaisesRegex(RuntimeError, "do not start the sweep"):
                runtime.verify_smoke(root, "tabpfn", "f"*64)

    def test_metadata_only_plan_requires_all_294_tasks(self):
        tasks = [{"backend": backend, "dataset": f"d{i}", "splits": list(range(15 if i < 74 else 14))}
                 for backend in runtime.BACKENDS for i in range(98)]
        plan = {"tasks": tasks, "workers": 8, "cpus_per_worker": 4, "source_commit": "c"*40,
                "official_sha256": runtime.PINNED_SPLIT_SHA256}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"plan.json"
            path.write_text(json.dumps(plan))
            self.assertEqual(runtime.verify_task_plan(path, "c"*40)["backend_splits"], 4338)
            incomplete = copy.deepcopy(plan)
            incomplete["tasks"].pop()
            path.write_text(json.dumps(incomplete))
            with self.assertRaisesRegex(ValueError, "full pinned three-backend inventory"):
                runtime.verify_task_plan(path, "c"*40)

    def test_owned_child_output_is_live_and_retained_before_child_completion(self):
        first_output = threading.Event()

        class Observer(io.StringIO):
            def write(self, value):
                result = super().write(value)
                if "first" in self.getvalue():
                    first_output.set()
                return result

        output = Observer()
        outcome = {}
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory)/"owned.log"
            command = [sys.executable, "-c", "import time; print('first', flush=True); time.sleep(.5); print('second', flush=True)"]

            def launch():
                try:
                    outcome["code"] = runtime.run_logged(command, log, cwd=directory, env=os.environ.copy(),
                                                         timeout=3, output=output, term_grace=.2)
                except BaseException as error:
                    outcome["error"] = error

            caller = threading.Thread(target=launch)
            caller.start()
            try:
                self.assertTrue(first_output.wait(timeout=2), outcome)
                self.assertTrue(caller.is_alive(), "Output was buffered until the child finished.")
                self.assertIn("first", log.read_text())
            finally:
                caller.join(timeout=4)
            self.assertFalse(caller.is_alive())
            self.assertNotIn("error", outcome)
            self.assertEqual(outcome["code"], 0)
            self.assertEqual(output.getvalue(), "first\nsecond\n")
            self.assertEqual(log.read_text(), output.getvalue())

    def test_quiet_owned_child_timeout_kills_its_group_and_preserves_an_unrelated_child(self):
        # A TERM-resistant owned child proves the bounded KILL path; a distinct
        # fixture session proves cleanup does not target other running work.
        unrelated = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)
        try:
            with tempfile.TemporaryDirectory() as directory:
                output = io.StringIO()
                log = Path(directory)/"quiet.log"
                command = [sys.executable, "-c", "import os,signal,time; signal.signal(signal.SIGTERM,signal.SIG_IGN); print(os.getpid(),flush=True); time.sleep(60)"]
                previous_handler = runtime.signal.getsignal(runtime.signal.SIGTERM)
                began = time.monotonic()
                with self.assertRaises(subprocess.TimeoutExpired):
                    runtime.run_logged(command, log, cwd=directory, env=os.environ.copy(),
                                       timeout=.5, output=output, term_grace=.1)
                self.assertLess(time.monotonic()-began, 3)
                pid = int(output.getvalue().strip())
                with self.assertRaises(ProcessLookupError):
                    os.kill(pid, 0)
                self.assertEqual(log.read_text(), output.getvalue())
                self.assertIsNone(unrelated.poll())
                self.assertIs(runtime.signal.getsignal(runtime.signal.SIGTERM), previous_handler)
        finally:
            unrelated.terminate()
            unrelated.wait(timeout=3)

    def test_owned_child_gets_a_bounded_grace_window_to_finish_lease_cleanup(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            marker = root/"lease-cleaned"
            code = """import pathlib,signal,sys,time
def cleanup(signum,frame):
    time.sleep(.15)
    pathlib.Path(sys.argv[1]).write_text('cleaned')
    print('cleanup complete',flush=True)
    raise SystemExit(0)
signal.signal(signal.SIGTERM,cleanup)
print('ready',flush=True)
time.sleep(60)
"""
            output = io.StringIO()
            with self.assertRaises(subprocess.TimeoutExpired):
                runtime.run_logged([sys.executable, "-c", code, str(marker)], root/"grace.log",
                                   cwd=root, env=os.environ.copy(), timeout=.5, output=output, term_grace=.6)
            self.assertEqual(marker.read_text(), "cleaned")
            self.assertIn("cleanup complete", output.getvalue())

    def test_stop_event_cancels_a_quiet_owned_child_without_waiting_for_timeout(self):
        stop = threading.Event()
        ready = threading.Event()
        outcome = {}

        class Observer(io.StringIO):
            def write(self, value):
                result = super().write(value)
                if self.getvalue().strip():
                    ready.set()
                return result

        output = Observer()
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory)/"stopped.log"

            def launch():
                try:
                    runtime.run_logged([sys.executable, "-c", "import os,time; print(os.getpid(),flush=True); time.sleep(60)"],
                        log, cwd=directory, env=os.environ.copy(), timeout=10, output=output, term_grace=.1, stop_event=stop)
                except BaseException as error:
                    outcome["error"] = error

            caller = threading.Thread(target=launch)
            caller.start()
            try:
                self.assertTrue(ready.wait(timeout=2))
                began = time.monotonic()
                stop.set()
                caller.join(timeout=2)
                self.assertFalse(caller.is_alive())
                self.assertLess(time.monotonic()-began, 2)
                self.assertIsInstance(outcome["error"], RuntimeError)
                self.assertIn("stop requested", str(outcome["error"]))
                with self.assertRaises(ProcessLookupError):
                    os.kill(int(output.getvalue().strip()), 0)
                self.assertEqual(log.read_text(), output.getvalue())
            finally:
                stop.set()
                caller.join(timeout=2)
        with patch(runtime.__name__+".subprocess.Popen", side_effect=AssertionError("must not launch")):
            with self.assertRaisesRegex(RuntimeError, "stop requested before launch"):
                runtime.run_logged(["unused"], "unused.log", cwd=".", env={}, timeout=1, stop_event=stop)

    def test_live_progress_events_are_compact_flushed_json(self):
        class Observer(io.StringIO):
            flushes = 0

            def flush(self):
                self.flushes += 1
                return super().flush()

        output = Observer()
        with redirect_stdout(output):
            runtime.progress("phase_start", phase="dispatch")
            runtime.progress("dependency_verified", dependency="fixture", sha256="a"*64)
            runtime.progress("phase_complete", phase="dispatch", exit_code=0)
        events = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertEqual([event["event"] for event in events], ["phase_start", "dependency_verified", "phase_complete"])
        self.assertGreaterEqual(output.flushes, 3)
        self.assertGreater(runtime.TERMINATION_GRACE_SECONDS, 10)


if __name__ == "__main__":
    unittest.main()
