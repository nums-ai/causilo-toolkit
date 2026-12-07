"""Small structural fixtures; no official results, subprocesses or model work."""

from contextlib import ExitStack
import copy
import csv
import json
import importlib.util
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from tfm_toolkit.tools.context.per_query_context_selection import suite


class SuiteTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.manifest = self.root / "manifest.csv"
        self.rows = []
        for dataset, task in (("alpha", "regression"), ("beta", "binary")):
            for mode in ("light", "default"):
                self.rows.append(dict(dataset=dataset, split_id=f"{dataset}/r0f0", task_type=task,
                    mode=mode, train_row_sha256="a" * 64, test_row_sha256="b" * 64))
        self.write_manifest()
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.object(suite, "EXPECTED_DATASETS", 2))
        self.stack.enter_context(patch.object(suite, "EXPECTED_SPLITS", 2))
        self.stack.enter_context(patch.object(suite, "SPLIT_MANIFEST_SHA256", suite.file_sha256(self.manifest)))
        self.bundles = {}
        for dataset, task in (("alpha", "regression"), ("beta", "binary")):
            directory = self.root / dataset
            directory.mkdir()
            for filename, count in (("train.csv", 32), ("test.csv", 30)):
                with (directory / filename).open("w", newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(["feature", "target"])
                    writer.writerows((i, i % 2) for i in range(count))
            metadata = dict(dataset=dataset, split_id=f"{dataset}/r0f0", task_type=task,
                train_row_sha256="a" * 64, test_row_sha256="b" * 64,
                revision=suite.DATA_REVISION, license="structural-fixture-only", partition="iid",
                official_manifest_sha256=suite.SPLIT_MANIFEST_SHA256,
                inner_validation={"generator": "DataFoundry.BenchmarkTask.validation_split", "regime": "iid",
                                  "folds": [{"train": [0, 1], "validation": [2, 3]}]},
                classes=None if task == "regression" else [0, 1])
            (directory / "metadata.json").write_text(json.dumps(metadata))
            self.bundles[f"{dataset}/r0f0"] = str(directory)
        self.checkpoint = self.root / "fixture-checkpoint"
        self.checkpoint.write_bytes(b"not model weights")
        checkpoint = dict(path=str(self.checkpoint), sha256=suite.file_sha256(self.checkpoint), revision="fixture-revision")
        self.config = dict(backend="causilo", version="1.5.1", mode="light",
                           checkpoints={task: dict(checkpoint) for task in ("classification", "regression")})
        self.calls = []

    def write_manifest(self):
        with self.manifest.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(self.rows[0]))
            writer.writeheader()
            writer.writerows(self.rows)

    def plan(self, **options):
        return suite.plan_suite(self.manifest, options.pop("bundles", self.bundles),
            options.pop("backends", [self.config]), source_commit="c" * 40,
            output_root=str(self.root / "outputs with spaces"), python="/worker/python", **options)

    def fake_executor(self, argv, *, timeout, log_path):
        """Write structural artifacts for the argv; this simulates no model."""
        self.calls.append((argv, timeout))
        log_path.write_text("contract fixture; no inference\n")
        flags = {"--reuse-model", "--include-leaf", "--select-baseline", "--tune-selectors", "--include-hybrid", "--skip-numeric", "--include-bank"}
        config, i = {}, 3
        while i < len(argv):
            key = argv[i]
            if key in flags:
                config[key[2:].replace("-", "_")] = True
                i += 1
            elif key == "--embedding-columns":
                config["embedding_columns"] = argv[i + 1:]
                break
            else:
                config[key[2:].replace("-", "_")] = argv[i + 1]
                i += 2
        for field in ("k", "seed", "amortized_requests"):
            config[field] = int(config[field])
        if "bank_size" in config:
            config["bank_size"] = int(config["bank_size"])
        config["bank_global_fraction"] = float(config["bank_global_fraction"])
        config.setdefault("include_bank", False)
        config.setdefault("embedding_columns", [])
        output = Path(config["output"])
        output.mkdir()
        bundle = Path(config["bundle"])
        metadata = json.loads((bundle / "metadata.json").read_text())
        metadata["file_sha256"] = {name: suite.file_sha256(bundle / name) for name in ("train.csv", "test.csv", "metadata.json")}
        arms = suite._arms(config["candidate_arm"], config["backend"])
        measurements = {arm: dict(error=0., p95_single_query_ms=1., requests=30,
            actual_amortization=dict(requests=1000, wall_ms=1000.)) for arm in arms}
        selection, tuning = {"selected": "mixed"}, {"mixed": {"fixture": True}, "leaf": {"fixture": True}, "hybrid": {"fixture": True}}
        if config["include_bank"]:
            tuning["bank"] = {"fixture": True}
        mode = config.get("model_mode", config.get("tabpfn_fit_mode", "local-cached"))
        result = dict(git_commit="c" * 40, git_dirty=None, config=config, split=metadata, candidate_arm=config["candidate_arm"],
            checkpoint_sha256=config["checkpoint_sha256"], results=measurements,
            versions={suite.PACKAGES[config["backend"]]: suite.VERSIONS[config["backend"]]},
            backend_execution={"mode": mode}, baseline_selection=selection, inner_tuning=tuning,
            retrieval_checks={arm: {"peer_and_order_independent": True} for arm in arms[1:-1]})
        (output / "result.json").write_text(json.dumps(result))
        (output / "inner-selection.json").write_text(json.dumps(selection))
        (output / "inner-tuning.json").write_text(json.dumps(tuning))
        with (output / "predictions.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["arm", "query_position", "target", "prediction", "latency_ms", "classes", "task_type"])
            for arm in arms:
                for position in range(30):
                    prediction = str(position % 2) if metadata["task_type"] == "regression" else json.dumps([1., 0.] if position % 2 == 0 else [0., 1.])
                    writer.writerow([arm, position, position % 2, prediction, 1., json.dumps(metadata["classes"]), metadata["task_type"]])
        with (output / "amortization-requests.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["arm", "request_position", "query_position", "latency_ms"])
            for arm in arms[:-1]:
                writer.writerows((arm, request, request % 30, 1.) for request in range(1000))
        return subprocess.CompletedProcess(argv, 0)

    def test_pinned_manifest_and_duplicate_mode_hash_validation(self):
        self.assertEqual(len(suite.load_manifest(self.manifest)), 2)
        with patch.object(suite, "SPLIT_MANIFEST_SHA256", "0" * 64):
            with self.assertRaisesRegex(ValueError, "SHA256"):
                suite.load_manifest(self.manifest)
        self.rows[1]["train_row_sha256"] = "d" * 64
        self.write_manifest()
        with patch.object(suite, "SPLIT_MANIFEST_SHA256", suite.file_sha256(self.manifest)):
            with self.assertRaisesRegex(ValueError, "disagree"):
                suite.load_manifest(self.manifest)

    def test_deterministic_full_matrix_default_sensitivity_and_missing_bundles(self):
        kumo = dict(self.config, backend="kumo", version="0.3.0", mode="local-cached", size="small", regression_summary="mean")
        tabpfn = dict(self.config, backend="tabpfn", version="10.3.0", mode="fit_with_cache")
        configs = [kumo, self.config, tabpfn]
        plan = self.plan(backends=configs, bundles={"alpha/r0f0": self.bundles["alpha/r0f0"]}, include_default_sensitivity=True)
        again = self.plan(backends=configs[::-1], bundles={"alpha/r0f0": self.bundles["alpha/r0f0"]}, include_default_sensitivity=True)
        self.assertEqual(plan, again)
        self.assertFalse(plan["full_success_verified"])
        self.assertEqual(plan["planned_coverage"]["full_matrix_cases"], 24)
        self.assertEqual(plan["planned_coverage"]["missing_primary_backends"], [])
        self.assertEqual(sum(case["purpose"] == "default-sensitivity" for case in plan["cases"]), 6)
        self.assertEqual(sum(case["argv"] is None for case in plan["cases"]), 12)
        argv = plan["cases"][0]["argv"]
        for flag in ("--include-leaf", "--select-baseline", "--tune-selectors", "--include-hybrid", "--skip-numeric"):
            self.assertIn(flag, argv)
        self.assertEqual(argv[argv.index("--amortized-requests") + 1], "1000")
        self.assertEqual(argv[argv.index("--candidate-arm") + 1], "bank")
        self.assertEqual(argv[argv.index("--bank-size") + 1], "8")
        self.assertIn("outputs with spaces", argv[argv.index("--output") + 1])

    def test_bank_fraction_is_prespecified_validated_and_checked(self):
        original = self.plan(pilot_limit=1)
        plan = self.plan(pilot_limit=1, bank_global_fraction=0.25)
        case = plan["cases"][0]
        self.assertEqual(original["cases"][0]["bank_global_fraction"], 0.0)
        self.assertNotEqual(original["cases"][0]["case_id"], case["case_id"])
        self.assertEqual(plan["planned_coverage"]["bank_global_fraction"], 0.25)
        self.assertEqual(case["argv"][case["argv"].index("--bank-global-fraction") + 1], "0.25")
        report = suite.execute_suite(plan, timeout_seconds=10, executor=self.fake_executor)
        self.assertEqual(report["status_counts"], {"complete": 1})
        artifact = Path(case["output_dir"]) / "attempt-0001/artifacts/result.json"
        result = json.loads(artifact.read_text())
        result["config"]["bank_global_fraction"] = 0.0
        artifact.write_text(json.dumps(result))
        report = suite.execute_suite(plan, timeout_seconds=10, executor=self.fake_executor)
        self.assertEqual(report["status_counts"], {"invalid_complete_receipt": 1})
        for fraction in (-0.1, 1.1, float("nan"), float("inf"), True, "0.2"):
            with self.subTest(fraction=fraction), self.assertRaisesRegex(ValueError, "bank_global_fraction"):
                self.plan(bank_global_fraction=fraction)

    def test_actual_csv_records_bind_identity_and_prevent_short_predictions(self):
        original = self.plan(pilot_limit=1)
        self.assertEqual(original["cases"][0]["bundle"]["test_rows"], 30)
        path = Path(self.bundles["alpha/r0f0"]) / "test.csv"
        with path.open("a", newline="") as stream:
            csv.writer(stream).writerow(["quoted feature with a\nsecond line", 0])
        plan = self.plan(pilot_limit=1)
        self.assertEqual(plan["cases"][0]["bundle"]["test_rows"], 31)
        self.assertNotEqual(original["cases"][0]["case_id"], plan["cases"][0]["case_id"])
        report = suite.execute_suite(plan, timeout_seconds=10, executor=self.fake_executor)
        self.assertEqual(report["status_counts"], {"invalid_artifacts": 1})
        self.assertFalse((Path(plan["cases"][0]["output_dir"]) / "complete.json").exists())
        # Independent saved-row validation also refuses a self-reported 30-row subset.
        output = Path(plan["cases"][0]["output_dir"]) / "attempt-0001/artifacts"
        result = json.loads((output / "result.json").read_text())
        with self.assertRaisesRegex(ValueError, "actual test.csv"):
            suite._verify_requests(result, output, 31)

    def test_optional_ordered_positions_match_pinned_hashes_and_csv_count(self):
        # Structural hashes use the source protocol's ordered little-endian int64 bytes.
        import hashlib
        import struct
        positions = {"train": list(range(32)), "test": list(range(100, 130))}
        hashes = {role: hashlib.sha256(b"".join(struct.pack("<q", p) for p in values)).hexdigest()
                  for role, values in positions.items()}
        for row in self.rows:
            if row["dataset"] == "alpha":
                row.update({f"{role}_row_sha256": value for role, value in hashes.items()})
        self.write_manifest()
        path = Path(self.bundles["alpha/r0f0"]) / "metadata.json"
        metadata = json.loads(path.read_text())
        metadata.update({f"{role}_positions": values for role, values in positions.items()})
        metadata.update({f"{role}_row_sha256": value for role, value in hashes.items()})
        with patch.object(suite, "SPLIT_MANIFEST_SHA256", suite.file_sha256(self.manifest)):
            metadata["official_manifest_sha256"] = suite.SPLIT_MANIFEST_SHA256
            path.write_text(json.dumps(metadata))
            self.assertEqual(self.plan(pilot_limit=1)["cases"][0]["bundle"]["status"], "ready")
            for role in ("train", "test"):
                bad = copy.deepcopy(metadata)
                bad[f"{role}_positions"].reverse()
                path.write_text(json.dumps(bad))
                bundle = self.plan(pilot_limit=1)["cases"][0]["bundle"]
                self.assertEqual(bundle["status"], "invalid_bundle")
                self.assertIn("pinned row hash", bundle["error"])
            path.write_text(json.dumps(metadata))
            with (path.parent / "test.csv").open("a", newline="") as stream:
                csv.writer(stream).writerow(["extra", 0])
            bundle = self.plan(pilot_limit=1)["cases"][0]["bundle"]
            self.assertEqual(bundle["status"], "invalid_bundle")
            self.assertIn("actual test.csv row count", bundle["error"])

    def test_shards_are_disjoint_and_pilot_limit_is_explicit(self):
        full = self.plan()
        first = self.plan(shard_index=0, shard_count=2)
        second = self.plan(shard_index=1, shard_count=2)
        a, b = ({case["case_id"] for case in plan["cases"]} for plan in (first, second))
        self.assertFalse(a & b)
        self.assertEqual(a | b, {case["case_id"] for case in full["cases"]})
        pilot = self.plan(shard_index=0, shard_count=2, pilot_limit=1)
        self.assertEqual(pilot["planned_coverage"]["selected_cases"], 1)
        self.assertEqual(pilot["planned_coverage"]["shard_cases"], 3)
        self.assertEqual(pilot["planned_coverage"]["full_matrix_cases"], 6)
        with self.assertRaises(ValueError):
            self.plan(shard_index=2, shard_count=2)

    def test_explicit_auxiliary_hybrid_candidate_does_not_allocate_a_bank(self):
        plan = self.plan(candidate_arm="hybrid", pilot_limit=1)
        self.assertNotIn("--include-bank", plan["cases"][0]["argv"])
        self.assertIn("--include-hybrid", plan["cases"][0]["argv"])
        self.assertIsNone(plan["cases"][0]["bank_size"])
        report = suite.execute_suite(plan, timeout_seconds=10, executor=self.fake_executor)
        self.assertEqual(report["status_counts"], {"complete": 1})

    def test_missing_pins_and_incomplete_saved_requests_cannot_complete(self):
        bad = dict(self.config, version="unversioned")
        with self.assertRaisesRegex(ValueError, "pinned backend version"):
            self.plan(backends=[bad])
        plan = self.plan(pilot_limit=1)
        def incomplete(argv, **options):
            process = self.fake_executor(argv, **options)
            path = Path(argv[argv.index("--output") + 1]) / "amortization-requests.csv"
            lines = path.read_text().splitlines()
            path.write_text("\n".join(lines[:-1]) + "\n")
            return process
        report = suite.execute_suite(plan, timeout_seconds=10, executor=incomplete)
        self.assertEqual(report["status_counts"], {"invalid_artifacts": 1})
        self.assertFalse((Path(plan["cases"][0]["output_dir"]) / "complete.json").exists())

    def test_complete_artifacts_resume_and_tampered_receipts_do_not(self):
        plan = self.plan(pilot_limit=1)
        report = suite.execute_suite(plan, timeout_seconds=10, executor=self.fake_executor)
        self.assertEqual(report["status_counts"], {"complete": 1})
        self.assertFalse(report["full_success_verified"])
        resumed = suite.execute_suite(plan, timeout_seconds=10, executor=self.fake_executor)
        self.assertEqual(resumed["status_counts"], {"resumed_complete": 1})
        self.assertEqual(len(self.calls), 1)
        completed = Path(plan["cases"][0]["output_dir"]) / "complete.json"
        receipt = json.loads(completed.read_text())
        receipt["source_commit"] = "f" * 40
        completed.write_text(json.dumps(receipt))
        rejected = suite.execute_suite(plan, timeout_seconds=10, executor=self.fake_executor)
        self.assertEqual(rejected["status_counts"], {"invalid_complete_receipt": 1})
        self.assertEqual(len(self.calls), 1)

    @unittest.skipUnless(importlib.util.find_spec("sklearn"), "Optional classification scoring dependency")
    def test_binary_probability_artifacts_are_validated(self):
        plan = self.plan(shard_index=3, shard_count=6)
        self.assertEqual(plan["cases"][0]["partition"]["task_type"], "binary")
        report = suite.execute_suite(plan, timeout_seconds=10, executor=self.fake_executor)
        self.assertEqual(report["status_counts"], {"complete": 1})
        prediction = Path(plan["cases"][0]["output_dir"]) / "attempt-0001/artifacts/predictions.csv"
        prediction.write_text(prediction.read_text() + "extra,bad,row\n")
        rejected = suite.execute_suite(plan, timeout_seconds=10, executor=self.fake_executor)
        self.assertEqual(rejected["status_counts"], {"invalid_complete_receipt": 1})

    def test_failed_and_timeout_attempts_retained_without_implicit_retry(self):
        plan = self.plan(pilot_limit=1)
        def failed(argv, **options):
            return subprocess.CompletedProcess(argv, 9)
        first = suite.execute_suite(plan, timeout_seconds=10, executor=failed)
        self.assertEqual(first["status_counts"], {"failed": 1})
        retained = suite.execute_suite(plan, timeout_seconds=10, executor=self.fake_executor)
        self.assertEqual(retained["status_counts"], {"retained_previous_failure": 1})
        def timed_out(argv, **options):
            raise subprocess.TimeoutExpired(argv, options["timeout"])
        second = suite.execute_suite(plan, timeout_seconds=10, executor=timed_out, retry_failed=True)
        self.assertEqual(second["status_counts"], {"timeout": 1})
        final = suite.execute_suite(plan, timeout_seconds=10, executor=self.fake_executor, retry_failed=True)
        self.assertEqual(final["status_counts"], {"complete": 1})
        directory = Path(plan["cases"][0]["output_dir"])
        statuses = [json.loads((directory / f"attempt-{i:04d}/receipt.json").read_text())["status"] for i in (1, 2, 3)]
        self.assertEqual(statuses, ["failed", "timeout", "complete"])

    def test_running_attempt_and_changed_input_never_restart_silently(self):
        plan = self.plan(pilot_limit=1)
        directory = Path(plan["cases"][0]["output_dir"])
        attempt = directory / "attempt-0001"
        attempt.mkdir(parents=True)
        (attempt / "receipt.json").write_text(json.dumps({"status": "running"}))
        report = suite.execute_suite(plan, timeout_seconds=10, executor=self.fake_executor, retry_failed=True)
        self.assertEqual(report["status_counts"], {"unconfirmed_previous_attempt": 1})
        self.assertFalse(self.calls)
        train = Path(self.bundles["alpha/r0f0"]) / "train.csv"
        train.write_text(train.read_text() + "100,0\n")
        changed = suite.execute_suite(plan, timeout_seconds=10, executor=self.fake_executor)
        self.assertEqual(changed["status_counts"], {"input_changed_or_unavailable": 1})
        self.assertFalse(self.calls)

    def test_metadata_schema_changes_rekey_cases_and_plan_edits_are_rejected(self):
        plan = self.plan(pilot_limit=1)
        metadata = Path(self.bundles["alpha/r0f0"]) / "metadata.json"
        value = json.loads(metadata.read_text())
        value["feature_schema"] = {"typed_fixture": True}
        metadata.write_text(json.dumps(value))
        changed = self.plan(pilot_limit=1)
        self.assertNotEqual(plan["cases"][0]["case_id"], changed["cases"][0]["case_id"])
        edited = copy.deepcopy(changed)
        edited["cases"][0]["argv"].append("--unplanned")
        with self.assertRaisesRegex(ValueError, "changed after"):
            suite.execute_suite(edited, timeout_seconds=10, executor=self.fake_executor)


if __name__ == "__main__":
    unittest.main()
