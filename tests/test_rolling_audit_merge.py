"""Small offline report-integrity contracts; no datasets or provider imports."""

from copy import deepcopy
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


# Exercise the stdlib-only merger without loading optional model/data packages.
SOURCE = Path(__file__).resolve().parents[1] / "src/tfm_toolkit/tools/evaluation/rolling_forecast_backtests/merge_audits.py"
MODULE = importlib.util.spec_from_file_location("rolling_audit_merger", SOURCE)
merger = importlib.util.module_from_spec(MODULE)
MODULE.loader.exec_module(merger)


def result(name, number=1):
    return dict(configuration=name, windows=number, output_rows=number * 20,
        canonical_output_sha256="f" * 64, fixture_generation_calls=number,
        replay_cache_hits=0, unavailable_inputs_exposed=0,
        baseline={"MASE[0.5]": 1., "mean_weighted_sum_quantile_loss": .2},
        replay={"MASE[0.5]": 1., "mean_weighted_sum_quantile_loss": .2}, elapsed_seconds=.1)


def report(names, results):
    records = [dict(path="dataset/D/data.arrow", bytes=42, sha256="e" * 64)]
    return dict(scope=merger.SCOPE, gift_revision="a" * 40, data_revision="b" * 40,
        toolkit_commit="c" * 40, manifest_sha256="d" * 64, staged_manifest_sha256="e" * 64,
        observed_data=dict(files=records, manifest_sha256=sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()),
        data_identity_evidence="upstream_file_digests_verified",
        dependency_versions=dict(numpy="1.26.4", pandas="2.2.3", gluonts="0.15.1", datasets="2.17.1"),
        spec=dict(backend="fixture:deterministic", model_revision="1", implementation_revision="1", settings_json="{}"),
        seed=0, configurations_expected=97, requested_configurations=list(names),
        configurations_completed=len(results), results=deepcopy(results))


class AuditMergeTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.names = [f"fixture_{i}/D/short" for i in range(97)]
        self.expected = self.write("expected.json", report(self.names, [result(self.names[0])]))

    def write(self, name, payload):
        path = self.root / name
        path.write_text(json.dumps(payload))
        return path

    def test_complete_disjoint_merge_keeps_source_hashes_and_original_order(self):
        shard = self.write("shard.json", report(list(reversed(self.names[1:])),
                          [result(name, 2) for name in reversed(self.names[1:])]))
        frozen = {path: path.read_bytes() for path in (self.expected, shard)}
        merged = merger.merge_reports(self.expected, [shard, self.expected])
        self.assertTrue(merged["complete_fixture_coverage"])
        self.assertFalse(merged["goal_completion_claimed"])
        self.assertEqual(merged["configurations_completed"], 97)
        self.assertEqual([r["configuration"] for r in merged["results"]], self.names)
        self.assertEqual(merged["windows"], 193)
        for receipt in merged["source_reports"]:
            path = Path(receipt["path"])
            self.assertEqual(receipt["sha256"], sha256(frozen[path]).hexdigest())
            self.assertEqual(path.read_bytes(), frozen[path])

    def test_missing_coverage_requires_explicit_partial_and_never_claims_full(self):
        with self.assertRaisesRegex(ValueError, "Missing 96"):
            merger.merge_reports(self.expected, [self.expected])
        merged = merger.merge_reports(self.expected, [self.expected], allow_partial=True)
        self.assertFalse(merged["complete_fixture_coverage"])
        self.assertEqual(merged["missing_configurations"], self.names[1:])

    def test_overlapping_and_unexpected_configurations_rejected(self):
        with self.assertRaisesRegex(ValueError, "Duplicate completed"):
            merger.merge_reports(self.expected, [self.expected, self.expected], allow_partial=True)
        path = self.write("other.json", report(["other/D/short"], [result("other/D/short")]))
        with self.assertRaisesRegex(ValueError, "Unexpected requested"):
            merger.merge_reports(self.expected, [path], allow_partial=True)

    def test_mixed_commits_need_explicit_allowlist_but_cannot_bypass_common_pins(self):
        payload = report(self.names[1:], [result(self.names[1])])
        payload["toolkit_commit"] = "9" * 40
        path = self.write("new-commit.json", payload)
        with self.assertRaisesRegex(ValueError, "not explicitly allowed"):
            merger.merge_reports(self.expected, [path], allow_partial=True)
        merged = merger.merge_reports(self.expected, [path], allow_partial=True,
                                     allowed_toolkit_commits=["c" * 40, "9" * 40])
        self.assertEqual(merged["source_reports"][0]["toolkit_commit"], "9" * 40)
        for key, changed in (("gift_revision", "8" * 40), ("staged_manifest_sha256", "8" * 64),
                             ("dependency_versions", {**payload["dependency_versions"], "numpy":"other"}),
                             ("spec", {**payload["spec"], "implementation_revision":"other"})):
            with self.subTest(key=key):
                path = self.write("changed.json", {**payload, key:changed})
                with self.assertRaisesRegex(ValueError, "pins differ"):
                    merger.merge_reports(self.expected, [path], allow_partial=True,
                                         allowed_toolkit_commits=["c" * 40, "9" * 40])

    def test_metric_tolerance_and_exact_nonfinite_population(self):
        payload = report(self.names[:1], [result(self.names[0])])
        item = payload["results"][0]
        for nonfinite in ("nan", "inf", "-inf"):
            item["baseline"]["MASE[0.5]"] = item["replay"]["MASE[0.5]"] = nonfinite
            path = self.write("nonfinite.json", payload)
            self.assertEqual(merger.merge_reports(self.expected, [path], allow_partial=True)["configurations_completed"], 1)
        item["replay"]["MASE[0.5]"] = "nan"
        with self.assertRaisesRegex(ValueError, "population differs"):
            merger.merge_reports(self.expected, [self.write("bad-nonfinite.json", payload)], allow_partial=True)
        item["baseline"]["MASE[0.5]"] = 1.
        item["replay"]["MASE[0.5]"] = 1. + 2e-6
        with self.assertRaisesRegex(ValueError, "tolerance exceeded"):
            merger.merge_reports(self.expected, [self.write("bad-metric.json", payload)], allow_partial=True)

    def test_subset_observed_files_must_match_expected_and_union_must_cover_full_data(self):
        expected = json.loads(self.expected.read_text())
        records = expected["observed_data"]["files"] + [dict(path="other/H/data.arrow", bytes=99, sha256="9" * 64)]
        expected["observed_data"] = dict(files=records,
            manifest_sha256=sha256(json.dumps(records, sort_keys=True).encode()).hexdigest())
        self.expected = self.write("expected-full-data.json", expected)
        shard = report(self.names, [result(name) for name in self.names])
        path = self.write("partial-data.json", shard)
        with self.assertRaisesRegex(ValueError, "Missing observed data"):
            merger.merge_reports(self.expected, [path])
        partial = merger.merge_reports(self.expected, [path], allow_partial=True)
        self.assertEqual(partial["configurations_completed"], 97)
        self.assertFalse(partial["complete_fixture_coverage"])
        self.assertEqual(partial["missing_observed_data_files"], ["other/H/data.arrow"])
        other = report(self.names[:1], [])
        other["observed_data"] = dict(files=records[1:],
            manifest_sha256=sha256(json.dumps(records[1:], sort_keys=True).encode()).hexdigest())
        full = merger.merge_reports(self.expected, [path, self.write("other-data.json", other)])
        self.assertTrue(full["complete_fixture_coverage"])
        bad_record = dict(records[1], bytes=1)
        other["observed_data"] = dict(files=[bad_record],
            manifest_sha256=sha256(json.dumps([bad_record], sort_keys=True).encode()).hexdigest())
        with self.assertRaisesRegex(ValueError, "differs from expected pinned"):
            merger.merge_reports(self.expected, [path, self.write("wrong-file.json", other)])

    def test_invalid_counts_future_reads_and_digest_tampering_rejected(self):
        for key, value in (("windows", 0), ("output_rows", 1), ("fixture_generation_calls", 2),
                           ("replay_cache_hits", True), ("unavailable_inputs_exposed", 1),
                           ("canonical_output_sha256", "invalid"), ("elapsed_seconds", -1)):
            payload = report(self.names[:1], [result(self.names[0])])
            payload["results"][0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                merger.merge_reports(self.expected, [self.write("bad-result.json", payload)], allow_partial=True)
        payload = report(self.names[:1], [result(self.names[0])])
        payload["observed_data"]["files"][0]["sha256"] = "9" * 64
        with self.assertRaisesRegex(ValueError, "checksum differs"):
            merger.merge_reports(self.expected, [self.write("bad-data.json", payload)], allow_partial=True)

    def test_cli_is_provider_free_and_refuses_to_overwrite_source_report(self):
        output = self.root / "merged.json"
        command = [sys.executable, str(SOURCE), "--expected-report", str(self.expected),
                   "--reports", str(self.expected), "--allow-partial", "--output"]
        subprocess.run([*command, str(output)], check=True, capture_output=True, text=True)
        self.assertFalse(json.loads(output.read_text())["complete_fixture_coverage"])
        before = self.expected.read_bytes()
        attempt = subprocess.run([*command, str(self.expected)], capture_output=True, text=True)
        self.assertNotEqual(attempt.returncode, 0)
        self.assertEqual(before, self.expected.read_bytes())


if __name__ == "__main__":
    unittest.main()
