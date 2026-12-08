"""Fake-process cohort contracts: no torch imports, workers, models or jobs."""

from collections import Counter
import json
from pathlib import Path
import signal
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from tfm_toolkit.tools.context.per_query_context_selection import pool_cohort


class FakeNode:
    def __init__(self, *, fail=None, hang=None, launch_error=None, interrupt=False, gpu_count=8):
        self.now = 100.
        self.fail, self.hang, self.launch_error = fail, hang, launch_error
        self.interrupt, self.gpu_count = interrupt, gpu_count
        self.processes, self.launches, self.probes, self.signals = [], [], [], []
        self.poll_started = False

    def clock(self):
        return self.now

    def sleep(self, seconds):
        if self.interrupt:
            raise KeyboardInterrupt()
        self.now += seconds

    def probe(self, argv, **options):
        self.probes.append((argv, options))
        return subprocess.CompletedProcess(argv, 0,
            json.dumps(dict(cuda_available=True, device_count=self.gpu_count)) + "\n", "")

    def launch(self, argv, **options):
        if self.poll_started:
            raise AssertionError("All eight cases must launch before any monitoring")
        index = len(self.launches)
        self.launches.append((argv, options))
        options["stdout"].write(f"fake worker {index}; no inference\n".encode())
        options["stdout"].flush()
        if index == self.launch_error:
            raise OSError("fixture launch failure")
        node = self

        class Process:
            pid = 7000 + index
            returncode = None

            def poll(self):
                node.poll_started = True
                if self.returncode is None and index != node.hang and node.now >= 100.4:
                    self.returncode = 7 if index == node.fail else 0
                return self.returncode

            def wait(self, timeout):
                code = self.poll()
                if code is None:
                    raise subprocess.TimeoutExpired(argv, timeout)
                return code

        process = Process()
        self.processes.append(process)
        return process

    def kill_group(self, pid, sig):
        self.signals.append((pid, sig))
        known = {process.pid: process for process in self.processes}
        if pid not in known:
            raise AssertionError("Attempt to signal an unowned process")
        process = known[pid]
        # The hung fake ignores TERM, exercising bounded escalation.
        if process.returncode is None and (pid != 7000 + (self.hang or 0) or sig == signal.SIGKILL):
            process.returncode = -sig


class PoolCohortTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.output = self.root / "cohort"
        self.source = "c" * 40

    def run_node(self, node, **options):
        return pool_cohort.run_cohort(self.source, self.output,
            model_python="/registered/model/python", controller_python="/registered/controller/python",
            worker_script="/worker/repo/src/tfm_toolkit/tools/context/per_query_context_selection/portable_large_pool.py",
            scratch_root=options.pop("scratch_root", self.root / "allocated-scratch"),
            env=options.pop("env", {}), affinity_getter=options.pop("affinity_getter", lambda: list(range(32))),
            probe_runner=node.probe, process_factory=node.launch, clock=node.clock,
            sleep=node.sleep, signal_group=node.kill_group, **options)

    def receipt(self):
        return json.loads((self.output / "cohort.json").read_text())

    def test_exact_fixed_cohort_gpu_mapping_private_paths_and_cpu_bounds(self):
        node = FakeNode()
        mapping = [f"GPU-{index}" for index in range(8)]
        result = self.run_node(node, env={"CUDA_VISIBLE_DEVICES": ",".join(mapping), "PRESERVED": "yes"})
        self.assertEqual(result, self.receipt())
        self.assertEqual(result["status"], "complete")
        self.assertFalse(result["full_success_verified"])
        self.assertEqual(Counter(case["backend"] for case in result["cases"]), {"causilo": 6, "kumo": 1, "tabpfn": 1})
        self.assertEqual([(case["fold"], case["k"]) for case in result["cases"][:6]],
                         [(fold, k) for fold in (0, 1) for k in (256, 512, 1024)])
        self.assertEqual([case["gpu"] for case in result["cases"]], mapping)
        self.assertEqual(len(node.probes), 1)
        probe_argv, probe_options = node.probes[0]
        self.assertEqual(probe_argv[:3], ["/registered/model/python", "-I", "-c"])
        self.assertEqual(probe_options["timeout"], 30)
        cpus, temporary, outputs = set(), set(), set()
        for index, (argv, options) in enumerate(node.launches):
            case = result["cases"][index]
            self.assertEqual(argv[:2], ["/registered/controller/python", "-I"])
            self.assertEqual(argv[argv.index("--benchmark-timeout") + 1], "84000")
            self.assertEqual(argv[argv.index("--code-revision") + 1], self.source)
            self.assertEqual(argv[argv.index("--license") + 1], pool_cohort.LICENSE)
            self.assertEqual(argv[argv.index("--dataset") + 1], "diamonds")
            self.assertTrue(options["start_new_session"])
            self.assertEqual(options["cwd"], "/worker/repo")
            self.assertFalse(cpus.intersection(case["cpu_affinity"]))
            cpus.update(case["cpu_affinity"])
            self.assertEqual(case["cpu_budget"], 4)
            self.assertIn("preexec_fn", options)
            env = options["env"]
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], mapping[index])
            self.assertEqual([env[key] for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")], ["6", "6", "1", "6"])
            self.assertEqual(env["PRESERVED"], "yes")
            temporary.add(env["TMPDIR"])
            self.assertEqual(env["TMPDIR"], case["scratch_path"])
            self.assertTrue(Path(env["TMPDIR"]).is_relative_to(self.root / "allocated-scratch"))
            self.assertFalse(Path(env["TMPDIR"]).is_relative_to(self.output))
            self.assertTrue(Path(env["TMPDIR"]).is_dir())
            self.assertFalse((self.output / Path(case["artifact_relative_path"]).parent / "tmp").exists())
            outputs.add(env["RESULT_DIR"])
            self.assertEqual(env["RESULT_DIR"], env["NUMS_RESULT_DIR"])
            self.assertEqual(case["status"], "complete")
            self.assertGreater(case["elapsed_seconds"], 0)
            self.assertTrue((self.output / case["worker_log"]).is_file())
            self.assertEqual(Path(env["RESULT_DIR"]), self.output / case["artifact_relative_path"])
        self.assertEqual(len(temporary), 8)
        self.assertEqual(len(outputs), 8)
        self.assertEqual(len(cpus), 32)
        self.assertFalse(node.signals)

    def test_scratch_cannot_live_in_results_including_symlink_aliases(self):
        node = FakeNode()
        for scratch in (self.output, self.output / "tmp"):
            with self.subTest(scratch=scratch), self.assertRaisesRegex(ValueError, "outside the output"):
                self.run_node(node, scratch_root=scratch)
        self.output.mkdir()
        alias = self.root / "output-alias"
        alias.symlink_to(self.output, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "outside the output"):
            self.run_node(node, scratch_root=alias / "tmp")
        self.assertFalse(node.probes)
        self.assertFalse(node.launches)
        self.assertFalse(list(self.output.iterdir()))

    def test_default_scratch_uses_tmpdir_and_never_deletes_existing_data(self):
        scratch = self.root / "allocated-scratch"
        scratch.mkdir()
        existing = scratch / "another-job"
        existing.mkdir()
        marker = existing / "keep"
        marker.write_text("untouched")
        result = self.run_node(FakeNode(), scratch_root=None, env={"TMPDIR": str(scratch)})
        session = Path(result["scratch_root"])
        self.assertEqual(session.parent, scratch)
        self.assertTrue(session.name.startswith("context-pool-cohort-"))
        self.assertEqual(marker.read_text(), "untouched")
        self.assertEqual(len(list(session.iterdir())), 8)
        first = session
        self.output = self.root / "second-cohort"
        second = self.run_node(FakeNode(), scratch_root=None, env={"TMPDIR": str(scratch)})
        self.assertNotEqual(first, Path(second["scratch_root"]))
        self.assertTrue(first.is_dir())
        self.assertEqual(marker.read_text(), "untouched")

    def test_unset_gpu_mapping_and_affinity_unavailable(self):
        node = FakeNode()
        result = self.run_node(node, affinity_getter=lambda: None)
        self.assertEqual(result["gpu_mapping"], list(map(str, range(8))))
        self.assertTrue(all(case["cpu_affinity"] is None for case in result["cases"]))
        self.assertTrue(all("preexec_fn" not in options for _, options in node.launches))
        assignments = pool_cohort._cpu_sets(list(range(200)))
        self.assertTrue(all(len(group) == 13 for group in assignments))
        self.assertEqual(len(set().union(*map(set, assignments))), 104)
        assignments = pool_cohort._cpu_sets(list(range(9)))
        self.assertEqual(sorted(map(len, assignments)), [1] * 7 + [2])

    def test_exactly_eight_real_visible_gpus_required_before_any_launch(self):
        node = FakeNode(gpu_count=7)
        with self.assertRaisesRegex(ValueError, "exactly eight"):
            self.run_node(node)
        self.assertFalse(node.launches)
        receipt = self.receipt()
        self.assertEqual(receipt["status"], "controller_failed")
        self.assertEqual(len(receipt["cases"]), 8)
        self.assertEqual({case["status"] for case in receipt["cases"]}, {"not_launched"})
        self.assertTrue((self.output / "gpu-probe.log").exists())

    def test_invalid_mapping_cpu_allocation_source_and_timeouts_do_not_launch(self):
        for mapping in ("0,1", "0,1,2,3,4,5,6,6", "0,1,2,3,4,5,6,", "0,1,2,3,4,5,6, 7"):
            with self.subTest(mapping=mapping), self.assertRaises(ValueError):
                self.run_node(FakeNode(), env={"CUDA_VISIBLE_DEVICES": mapping})
        for timeout in (0, 84001, True, 1.5):
            with self.subTest(timeout=timeout), self.assertRaises(ValueError):
                self.run_node(FakeNode(), case_timeout=timeout)
        with self.assertRaises(ValueError):
            self.run_node(FakeNode(), affinity_getter=lambda: list(range(7)))
        self.source = "HEAD"
        with self.assertRaisesRegex(ValueError, "source commit"):
            self.run_node(FakeNode())
        self.assertFalse(self.output.exists())

    def test_failed_case_is_retained_and_independent_cases_finish(self):
        node = FakeNode(fail=3)
        result = self.run_node(node)
        self.assertEqual(result["status"], "failed")
        self.assertEqual(Counter(case["status"] for case in result["cases"]), {"complete": 7, "failed": 1})
        self.assertEqual(result["cases"][3]["returncode"], 7)
        self.assertEqual({pid for pid, _ in node.signals}, {7003})
        fresh = FakeNode()
        with self.assertRaises(FileExistsError):
            self.run_node(fresh)
        self.assertFalse(fresh.probes)
        self.assertFalse(fresh.launches)
        self.assertEqual(self.receipt(), result)

    def test_hung_case_times_out_with_owned_group_escalation(self):
        node = FakeNode(hang=2)
        result = self.run_node(node, case_timeout=1)
        self.assertEqual(Counter(case["status"] for case in result["cases"]), {"complete": 7, "timeout": 1})
        self.assertGreaterEqual(result["cases"][2]["elapsed_seconds"], 1)
        self.assertEqual(node.signals, [(7002, signal.SIGTERM), (7002, signal.SIGKILL)])
        self.assertTrue(all(process.returncode is not None for process in node.processes))

    def test_partial_launch_failure_preserves_eight_cases_and_cleans_owned_groups(self):
        node = FakeNode(launch_error=3)
        with self.assertRaisesRegex(OSError, "launch failure"):
            self.run_node(node)
        receipt = self.receipt()
        self.assertEqual(receipt["status"], "controller_failed")
        self.assertEqual(Counter(case["status"] for case in receipt["cases"]),
                         {"cancelled": 3, "launch_failed": 1, "not_launched": 4})
        self.assertEqual({pid for pid, _ in node.signals}, {7000, 7001, 7002})
        self.assertTrue(all(process.returncode is not None for process in node.processes))
        self.assertTrue(all(options["stdout"].closed for _, options in node.launches))

    def test_interrupt_retains_every_case_and_cleans_all_eight_groups(self):
        node = FakeNode(interrupt=True)
        with self.assertRaises(KeyboardInterrupt):
            self.run_node(node)
        receipt = self.receipt()
        self.assertEqual(receipt["status"], "interrupted")
        self.assertEqual(len(receipt["cases"]), 8)
        self.assertEqual({case["status"] for case in receipt["cases"]}, {"interrupted"})
        self.assertEqual({pid for pid, _ in node.signals}, set(range(7000, 7008)))
        self.assertTrue(all(process.returncode is not None for process in node.processes))

    def test_cli_sigterm_raises_through_cleanup_and_restores_handler(self):
        previous = signal.getsignal(signal.SIGTERM)
        def interrupted_controller(*args, **kwargs):
            handler = signal.getsignal(signal.SIGTERM)
            self.assertTrue(callable(handler))
            handler(signal.SIGTERM, None)
        argv = ["pool_cohort", "--code-revision", self.source, "--model-python", "/registered/python"]
        with patch("sys.argv", argv), patch.object(pool_cohort, "run_cohort", interrupted_controller):
            with self.assertRaises(SystemExit) as raised:
                pool_cohort.main()
        self.assertEqual(raised.exception.code, 128 + signal.SIGTERM)
        self.assertEqual(signal.getsignal(signal.SIGTERM), previous)

    def test_registry_model_python_path(self):
        registry = self.root / "registry.json"
        registry.write_text(json.dumps({"beyondarena": {"python": "/registered/model/python"}}))
        self.assertEqual(pool_cohort.registered_model_python(registry), "/registered/model/python")
        registry.write_text(json.dumps({"beyondarena": {"python": "relative/python"}}))
        with self.assertRaisesRegex(ValueError, "absolute"):
            pool_cohort.registered_model_python(registry)


if __name__ == "__main__":
    unittest.main()
