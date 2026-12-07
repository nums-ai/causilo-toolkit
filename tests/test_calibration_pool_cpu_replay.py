"""Tiny source-selection, lifecycle and certification tests; no model workloads."""
import hashlib
import csv
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from tfm_toolkit.tools.decision.classification_probability_calibration.pool_cpu_replay import (
    BACKENDS, CERTIFICATION_FLAGS, backend_worker, benchmark_command, collect_backend,
    combine_reports, full_certification, run_cpu, select_sources,
)
from tfm_toolkit.tools.decision.classification_probability_calibration.source import file_hash

REQUEST, COMMIT = "a"*32, "b"*40
MODULE = "tfm_toolkit.tools.decision.classification_probability_calibration.pool_cpu_replay"


def complete_report(status="met"):
    return dict.fromkeys(CERTIFICATION_FLAGS, True) | {
        "attempted_datasets": 98, "expected_datasets": 98,
        "attempted_splits": 1446, "expected_splits": 1446,
        "successful_splits_by_budget": {"128": 1000, "512": 500, "full": 1446},
        "criterion_status": status, "comparisons": {"128_vs_strongest_fixed": {"macro_relative_change": -.03}}}


class PoolCPUReplayContracts(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.sweep = self.root/"sweep"
        self.sweep.mkdir()
        self.expected = {("d", "d/r0f0")}
        self.config = {"source_commit": COMMIT, "asset_root": "/inputs/beyondarena/data",
            "official_splits": "official.csv", "metadata": "metadata.csv", "metadata_sha256": "hash",
            "metadata_revision": "revision", "backends": {b: {"python": sys.executable,
                "factory": f"{b}:Model", "model_options": "opts.json", "provenance": "prov.json"}
                for b in BACKENDS}}
        self.config_path = self.root/"pool-config.json"
        self.config_path.write_text(json.dumps(self.config))

    def source(self, backend="causilo", *, state="attempted"):
        directory = self.sweep/"capture"/backend/"d"/"attempt-0001"
        directory.mkdir(parents=True)
        config = {"backend": backend, "seed": 19, "git_commit": COMMIT}
        record = {"backend": backend, "dataset": "d", "split_id": "d/r0f0", "regime": "iid",
                  "status": "failed", "reason": "Explicit tiny fixture failure"}
        (directory/"record.json").write_text(json.dumps(record))
        index = {"schema_version": 1, "metadata": config, "records": [{
            "backend": backend, "dataset": "d", "split_id": "d/r0f0", "path": "record.json",
            "sha256": file_hash(directory/"record.json")} ]}
        (directory/"capture-config.json").write_text(json.dumps(config))
        (directory/"record-index.json").write_text(json.dumps(index))
        receipts = self.sweep/"receipts"
        receipts.mkdir(exist_ok=True)
        receipt = {"task": {"backend": backend, "dataset": "d", "splits": ["d/r0f0"]},
            "state": state, "coverage": {"index_sha256": file_hash(directory/"record-index.json")},
            "capture_path": f"capture/{backend}/d/attempt-0001"}
        (receipts/f"{backend}--d.json").write_text(json.dumps(receipt))
        return directory

    def fake_completed_files(self, directory, backend, *, status="met", index_hash=None):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        blob = b'{"schema_version":1,"metadata":{},"records":[]}'
        (directory/"merged-index.json").write_bytes(blob)
        actual = hashlib.sha256(blob).hexdigest()
        (directory/"source-selection.json").write_text(json.dumps({
            "indexed_capture_records": 1446, "missing_official_splits": 0, "source_errors": []}))
        (directory/"worker-receipt.json").write_text(json.dumps({"state": "completed",
            "merged_index_sha256": actual, "capture_status_counts": {"ok": 1446}}))
        reports = {b: {"criterion_status": "unverified"} for b in BACKENDS}
        reports[backend] = complete_report(status)
        output = directory/"benchmark"
        output.mkdir()
        (output/"summary.json").write_text(json.dumps({"criterion_status": "unverified", "backends": reports}))
        (output/"reproduction.json").write_text(json.dumps({"index_sha256": index_hash or actual}))
        (output/"failures.json").write_text("[]")

    def test_only_official_attempt_and_dispatch_hash_are_selected(self):
        directory = self.source()
        # Later attempts never enter the source list, regardless of their scores.
        later = directory.parent/"attempt-0002"
        later.mkdir()
        (later/"record-index.json").write_text("{}")
        sources, hashes, report = select_sources(self.sweep, "causilo", self.expected)
        self.assertEqual(sources, [directory.resolve()])
        self.assertEqual(len(hashes), 1)
        self.assertEqual(report["missing_official_splits"], 0)
        (directory/"record-index.json").write_text((directory/"record-index.json").read_text()+" ")
        sources, _, report = select_sources(self.sweep, "causilo", self.expected)
        self.assertFalse(sources)
        self.assertEqual(report["missing_official_splits"], 1)
        self.assertIn("dispatch receipt hash", report["source_errors"][0]["reason"])

    def test_live_or_misbinding_receipt_cannot_be_replayed(self):
        self.source(state="running")
        sources, _, report = select_sources(self.sweep, "causilo", self.expected)
        self.assertFalse(sources)
        self.assertIn("not terminal", report["source_errors"][0]["reason"])
        receipt_path = self.sweep/"receipts/causilo--d.json"
        receipt = json.loads(receipt_path.read_text())
        receipt.update(state="attempted", capture_path="capture/causilo/d/attempt-0002")
        receipt_path.write_text(json.dumps(receipt))
        _, _, report = select_sources(self.sweep, "causilo", self.expected)
        self.assertEqual(report["error_count"], 1)

    def test_worker_snapshots_merge_then_invokes_source_verifying_cli(self):
        self.source()
        output = self.root/"request"/"causilo"
        output.mkdir(parents=True)
        calls = []
        with patch(MODULE+".read_official_manifest", return_value=self.expected):
            code = backend_worker(self.config, self.sweep, output, "causilo", COMMIT,
                                  execute=lambda argv: calls.append(argv) or 0)
        self.assertEqual(code, 0)
        snapshot = json.loads((output/"merged-index.json").read_text())
        self.assertEqual(len(snapshot["records"]), 1)
        self.assertTrue((output/"merge-report.json").exists())
        command = calls[0]
        self.assertIn("--asset-root", command)
        self.assertIn("--metadata-sha256", command)
        self.assertIn("--official-splits", command)
        self.assertNotIn("--input", command)
        self.assertEqual(json.loads((output/"worker-receipt.json").read_text())["capture_status_counts"],
                         {"failed": 1})

    def test_missing_inputs_are_reported_without_launching_benchmark(self):
        output = self.root/"request"/"kumo"
        output.mkdir(parents=True)
        with patch(MODULE+".read_official_manifest", return_value=self.expected):
            self.assertEqual(backend_worker(self.config, self.sweep, output, "kumo", COMMIT,
                                           execute=lambda argv: self.fail("No inputs")), 2)
        info = collect_backend(output, "kumo", exit_code=2)
        self.assertEqual(info["state"], "missing_inputs")
        self.assertIsNone(info["report"])
        self.assertEqual(info["missing_official_splits"], 1)

    def test_actual_backend_report_is_selected_and_snapshot_bound(self):
        output = self.root/"request"/"causilo"
        self.fake_completed_files(output, "causilo")
        report = collect_backend(output, "causilo", exit_code=0)
        self.assertEqual(report["report"]["criterion_status"], "met")
        self.assertTrue(report["full_certification_gates"])
        reproduction = output/"benchmark/reproduction.json"
        reproduction.write_text('{"index_sha256":"changed"}')
        failed = collect_backend(output, "causilo", exit_code=0)
        self.assertEqual(failed["state"], "error")
        self.assertIsNone(failed["report"])

    def test_combined_criterion_needs_all_actual_proofs_and_not_just_replay_completion(self):
        backends = {b: {"state": "completed", "report": complete_report(),
            "full_certification_gates": True, "missing_official_splits": 0, "error_count": 0}
            for b in BACKENDS}
        combine = lambda: combine_reports(backends, request_id=REQUEST, source_commit=COMMIT)
        self.assertEqual(combine()["criterion_status"], "met")
        backends["kumo"]["report"]["criterion_status"] = "not_met"
        self.assertEqual(combine()["criterion_status"], "not_met")
        backends["kumo"]["full_certification_gates"] = False
        partial = combine()
        self.assertEqual(partial["criterion_status"], "unverified")
        self.assertTrue(partial["replay_complete"])
        self.assertTrue(partial["continuation_required"])
        self.assertFalse(full_certification({**complete_report(), "all_methods_completed": False}))
        backends["kumo"]["full_certification_gates"] = True
        backends["kumo"]["report"]["all_methods_completed"] = False
        self.assertEqual(combine()["criterion_status"], "unverified")

    def test_worker_failure_before_receipt_is_an_error_not_missing_inputs(self):
        output = self.root/"early-failure"
        output.mkdir()
        result = collect_backend(output, "tabpfn", exit_code=1)
        self.assertEqual(result["state"], "error")
        self.assertEqual(result["error_count"], 1)

    def test_parallel_manager_masks_gpu_and_binds_three_disjoint_cpu_sets(self):
        calls = []
        def runner(command, log_path, **kwargs):
            backend = command[command.index("--worker")+1]
            directory = Path(command[command.index("--output")+1])
            self.fake_completed_files(directory, backend)
            calls.append((command, kwargs))
            Path(log_path).write_text("fixture worker log\n")
            return 0
        output = self.root/"request"
        with patch.object(os, "sched_getaffinity", return_value=set(range(12)), create=True), \
             patch.dict(os.environ, {"NUMS_REQUEST_ID": REQUEST}), patch("builtins.print"):
            report = run_cpu(self.config_path, self.sweep, output, COMMIT, REQUEST, 60, runner=runner)
        self.assertEqual(report["criterion_status"], "met")
        self.assertFalse(report["continuation_required"])
        self.assertEqual(len(calls), 3)
        rows = []
        for command, kwargs in calls:
            cpus = set(map(int, command[command.index("--cpu-list")+1].split(",")))
            self.assertEqual(len(cpus), 4)
            self.assertFalse(any(cpus & previous for previous in rows))
            rows.append(cpus)
            self.assertEqual(kwargs["env"]["CUDA_VISIBLE_DEVICES"], "")
            self.assertEqual(kwargs["env"]["OMP_NUM_THREADS"], "4")
            self.assertEqual(kwargs["term_grace"], 5)
            self.assertIsInstance(kwargs["stop_event"], threading.Event)
        with patch.dict(os.environ, {"NUMS_REQUEST_ID": REQUEST}):
            with self.assertRaises(FileExistsError):
                run_cpu(self.config_path, self.sweep, output, COMMIT, REQUEST, 60, runner=runner)

    def test_owned_worker_error_or_no_work_window_is_preserved_as_unverified(self):
        def failed(*args, **kwargs):
            raise RuntimeError("fixture owned-group deadline cleanup completed")
        with patch.object(os, "sched_getaffinity", return_value=set(range(12)), create=True), \
             patch.dict(os.environ, {"NUMS_REQUEST_ID": REQUEST}), patch("builtins.print"):
            report = run_cpu(self.config_path, self.sweep, self.root/"failed", COMMIT, REQUEST, 60,
                             runner=failed)
            self.assertEqual(report["criterion_status"], "unverified")
            self.assertTrue(report["continuation_required"])
            self.assertEqual(report["error_count"], 3)
            tiny = run_cpu(self.config_path, self.sweep, self.root/"short", COMMIT, REQUEST, .01,
                           runner=lambda *a, **k: self.fail("No remaining work window"))
            self.assertEqual(tiny["criterion_status"], "unverified")
            self.assertTrue(tiny["continuation_required"])

    def test_real_owned_process_runner_enforces_shared_deadline_and_reaps_children(self):
        from tfm_toolkit.tools.decision.classification_probability_calibration.pool_runtime import run_logged
        script = "import os,time; print(os.getpid(),flush=True); time.sleep(30)"
        def owned_fixture(command, log_path, **kwargs):
            # Exercise the real owned-group helper with tiny sleepers; production
            # benchmark affinity/argv bindings are checked by the preceding test.
            return run_logged([sys.executable, "-u", "-c", script], log_path, **kwargs)
        output = self.root/"deadline"
        start = time.monotonic()
        with patch.object(os, "sched_getaffinity", return_value=set(range(12)), create=True), \
             patch.dict(os.environ, {"NUMS_REQUEST_ID": REQUEST}), patch("builtins.print"):
            report = run_cpu(self.config_path, self.sweep, output, COMMIT, REQUEST, 15.3,
                             runner=owned_fixture)
        self.assertEqual(report["criterion_status"], "unverified")
        self.assertTrue(report["continuation_required"])
        self.assertLess(time.monotonic()-start, 5)
        for backend in BACKENDS:
            log = output/backend/"worker.log"
            self.assertTrue(log.exists())
            for line in log.read_text().splitlines():
                with self.assertRaises(ProcessLookupError):
                    os.kill(int(line), 0)

    def test_actual_capture_to_source_verified_benchmark_artifacts_stays_unverified(self):
        """Real 40-row producer/consumer path; only official inventory is synthetic."""
        import numpy as np
        import pandas as pd
        from tfm_toolkit.tools.decision.classification_probability_calibration import benchmark
        from tfm_toolkit.tools.decision.classification_probability_calibration.capture import capture, row_hash
        from tfm_toolkit.tools.decision.classification_probability_calibration.core2k import (
            freeze_config, record_entry, write_record_index,
        )
        from tfm_toolkit.tools.decision.classification_probability_calibration.source import (
            load_metadata, prepare_plan,
        )

        train, test = list(range(32)), list(range(32, 40))
        hashes = {("d", "d/r0f0"): (row_hash(train), row_hash(test))}
        frame = pd.DataFrame({"x": range(40)})
        labels = pd.Series([7, 2]*20)
        assets = self.root/"approved-fixture"
        key = hashlib.sha256(json.dumps("d", separators=(",", ":")).encode()).hexdigest()
        published = assets/"published-sources"/"beyondarena"/key
        published.mkdir(parents=True)
        frame.to_pickle(published/"X.pkl")
        labels.to_pickle(published/"y.pkl")
        (published/"splits.json").write_text(json.dumps([
            {"repeat": 0, "fold": 0, "train": train, "test": test}]))
        source_receipt = {"dataset": "d", "files": {name: file_hash(published/name)
                          for name in ("X.pkl", "y.pkl", "splits.json")}}
        (published/"receipt.json").write_text(json.dumps(source_receipt))
        metadata_path = self.root/"actual-metadata.csv"
        fields = ("dataset_name", "tabarena_task_name", "target_name", "task_type", "group_on", "time_on")
        with metadata_path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerow(dict(zip(fields, ("d", "d", "target", "random", "", ""))))
        metadata_hash = file_hash(metadata_path)
        metadata = load_metadata(metadata_path, metadata_hash)
        prepared, plan, target = prepare_plan("d", "d/r0f0", metadata["d"], frame, labels,
            {(0, 0): (train, test)}, 19, hashes[("d", "d/r0f0")])
        plan["backend"] = "causilo"
        self.assertEqual(len(plan["calibration_ids"]), 8)
        self.assertEqual(set(plan["budgets"]), {"full"})
        fits = []
        class ConstantFixture:
            classes_ = [7, 2]  # Deliberately not sklearn's sorted class order.
            def fit(self, X, y):
                fits.append(X.index.tolist())
                return self
            def predict_proba(self, X):
                return np.full((len(X), 2), .5)
        provenance = {"model_version": "constant-fixture", "execution_mode": "offline",
                      "device": "cpu", "job_id": "tiny-fixture", "git_commit": COMMIT,
                      "seed": 19, "dataset_receipt": source_receipt}
        record = capture(prepared, target, plan, ConstantFixture, {}, provenance)
        self.assertEqual(fits, [plan["model_fit_ids"]])
        self.assertEqual(record["classes"], [7, 2])
        directory = self.sweep/"capture/causilo/d/attempt-0001"
        (directory/"records").mkdir(parents=True)
        frozen = {"backend": "causilo", "factory": "fixture:ConstantFixture", "model_options": {},
                  "provenance": provenance, "seed": 19, "pool_fraction": .25, "cpus": 4,
                  "git_commit": COMMIT, "metadata_revision": "fixture-revision",
                  "metadata_sha256": metadata_hash, "official_revision": "fixture-revision"}
        freeze_config(directory/"capture-config.json", frozen)
        saved = directory/"records/fixture.json"
        saved.write_text(json.dumps(record, allow_nan=False))
        write_record_index(directory, frozen, [record_entry(directory, saved, record)])
        receipts = self.sweep/"receipts"
        receipts.mkdir()
        (receipts/"causilo--d.json").write_text(json.dumps({
            "task": {"backend": "causilo", "dataset": "d", "splits": ["d/r0f0"]},
            "state": "attempted", "capture_path": "capture/causilo/d/attempt-0001",
            "coverage": {"index_sha256": file_hash(directory/"record-index.json")}}))
        official = self.root/"actual-official-fixture.csv"
        with official.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("dataset", "split_id", "task_type", "train_row_sha256", "test_row_sha256"))
            writer.writerow(("d", "d/r0f0", "binary", *hashes[("d", "d/r0f0")]))
        config = {**self.config, "asset_root": str(assets), "official_splits": str(official),
                  "metadata": str(metadata_path), "metadata_sha256": metadata_hash,
                  "metadata_revision": "fixture-revision"}
        output = self.root/"actual-request/causilo"
        output.mkdir(parents=True)
        def execute(command):
            previous = sys.argv
            try:
                sys.argv = [command[3], *command[4:], "--bootstrap", "2"]
                benchmark.main()  # Real calibrators, source verification and output writer.
            finally:
                sys.argv = previous
            return 0
        # The only scientific substitutions are the fixture's inventory and
        # ordered partition hashes; real source bytes/labels/receipts are checked.
        with patch(MODULE+".read_official_manifest", return_value=self.expected), \
             patch.object(benchmark, "read_official_manifest", return_value=self.expected), \
             patch.object(benchmark, "read_official_partition_hashes", return_value=hashes), \
             patch("tfm_toolkit.tools.decision.classification_probability_calibration.source.resolve_source_commit",
                   return_value=COMMIT), redirect_stdout(io.StringIO()):
            code = backend_worker(config, self.sweep, output, "causilo", COMMIT, execute=execute)
        self.assertEqual(code, 0)
        actual = collect_backend(output, "causilo", exit_code=code)
        self.assertEqual(actual["state"], "completed")
        self.assertEqual(actual["error_count"], 0)
        self.assertEqual(actual["report"]["attempted_splits"], 1)
        self.assertEqual(actual["report"]["successful_splits_by_budget"]["full"], 1,
                         (output/"benchmark/failures.json").read_text())
        self.assertTrue(actual["report"]["all_methods_completed"])
        self.assertTrue(actual["report"]["official_partitions_verified"])
        self.assertTrue(actual["report"]["source_regimes_and_calibration_boundaries_verified"])
        self.assertEqual(actual["report"]["criterion_status"], "unverified")
        self.assertFalse(actual["full_certification_gates"])
        reproduction = json.loads((output/"benchmark/reproduction.json").read_text())
        self.assertEqual(reproduction["index_sha256"], file_hash(output/"merged-index.json"))
        scores = json.loads((output/"benchmark/scores.json").read_text())
        self.assertEqual(len(scores), 7)
        self.assertTrue(all(score["n_calibration_labels"] == 8 for score in scores))
        for score in scores:
            if score["method"] in ("raw", "blend"):
                self.assertAlmostEqual(score["log_loss"], float(np.log(2)))
                self.assertAlmostEqual(score["brier"], .5)
        self.assertTrue((output/"benchmark/reliability.json").exists())


if __name__ == "__main__":
    unittest.main()
