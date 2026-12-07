"""Small offline evidence fixtures; no datasets, backends or jobs are run."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tfm_toolkit.tools.interpretation.per_prediction_feature_attribution.report import build_report, main
from tfm_toolkit.tools.interpretation.per_prediction_feature_attribution.evaluation import REFERENCE_SEEDS, REFERENCE_BUDGETS


ROWS = [{"dataset_name": f"dataset_{i}", "task_id_str": str(i + 1),
         "num_features": "1" if i < 18 else "11"} for i in range(51)]


def shard(index=0, *, backend="causilo", converged=True):
    name = ROWS[index]["dataset_name"]
    width = int(ROWS[index]["num_features"])
    values = [1.] + [0.] * (width - 1)
    query = {"dataset": name, "query": 0, "prediction": 1.,
             "oracle_values": values, "reference_converged": True}
    if width <= 10:
        query["coalition_values"] = [0., 1.]
    else:
        vectors = [list(values), list(values), list(values)]
        if not converged:
            vectors = [values, [0., 1.] + [0.] * 9, [0., 0., 1.] + [0.] * 8]
            query["oracle_values"] = None
        query["reference_history"] = [{"budget": 4096, "seeds": list(REFERENCE_SEEDS),
                                        "vectors": vectors, "predictions": [1.] * 3,
                                        "baselines": [0.] * 3, "residuals": [0.] * 3,
                                        "converged": True}]
    records = [{"dataset": name, "backend": backend, "query": 0, "repeat": 0,
                "audit": "exact" if width <= 10 else "full_width", "method": method,
                "budget": 128, "values": values, "baseline": 0., "prediction": 1.,
                "elapsed_ms": elapsed, "requests": 1, "scored_rows": 32,
                # Deliberately untrusted cached score fields.
                "normalized_l1": 999., "top3_ndcg": 0., "residual": 999.}
               for method, elapsed in (("shap", 10.), ("shapiq", 9.), ("permutation", 5.))]
    return {"config": {"backend": backend, "dataset": [name], "queries": 1, "repeats": 1},
            "scope": "pilot", "commit": "unverified-source", "job_id": "fixture",
            "coverage": [{"dataset": row["dataset_name"], "backend": backend,
                          "status": "completed" if row["dataset_name"] == name else "not_selected",
                          "queries_completed": 1 if row["dataset_name"] == name else 0,
                          "model_setup_seconds": .2, "peak_cuda_bytes": 1024}
                         for row in ROWS], "queries": [query], "records": records,
            "method_failures": []}


def small_full_runs(*, wide_oracle_only=False, sparse_wide=False, nonconverged_index=None):
    """Synthetic 51-cell inventory, just two queries/two repeats per method.

    Tests patch protocol counts; these are arithmetic stubs, never acceptance
    artifacts or a locally executed benchmark corpus.
    """
    runs = []
    for i in range(51):
        run = shard(i, converged=i != nonconverged_index)
        wide = i >= 18
        run["config"].update(queries=2, repeats=2, oracle_only=wide and wide_oracle_only)
        run["coverage"][i]["queries_completed"] = 2
        query = run["queries"][0]
        query["oracle_cost"] = {"requests": 3, "scored_rows": 32, "elapsed_seconds": .1}
        if wide:
            stage = query["reference_history"][0]
            stage.update(requests=3, scored_rows=32, elapsed_seconds=.1)
            if i == nonconverged_index:
                query["reference_history"] = [dict(deepcopy(stage), budget=budget) for budget in REFERENCE_BUDGETS]
                query["oracle_cost"] = {"requests": 9, "scored_rows": 96, "elapsed_seconds": .3}
        run["queries"] = [dict(deepcopy(query), query=q) for q in range(2)]
        templates = run["records"]
        records = []
        for template in templates:
            if wide and sparse_wide and template["method"] != "permutation":
                continue
            budget = 128
            if wide:
                budget = {"permutation": (128, 500), "shap": (32, 220), "shapiq": (500, 2048)}[template["method"]][i % 2]
            for q in range(2):
                for repeat in ((999,) if wide and sparse_wide else range(2)):
                    records.append(dict(deepcopy(template), query=q, repeat=repeat, budget=budget))
        run["records"] = [] if wide and wide_oracle_only else records
        if wide and wide_oracle_only:
            run["scope"] = "oracle_collection"
        runs.append(run)
    return runs


class AttributionReportTests(unittest.TestCase):
    def build(self, *runs):
        with patch("tfm_toolkit.tools.interpretation.per_prediction_feature_attribution.report.manifest",
                   return_value=deepcopy(ROWS)):
            return build_report(list(runs), "mocked-pinned-manifest.csv")

    def test_passing_pilot_retains_all_153_cells_and_cannot_pass_full_scope(self):
        result = self.build(shard())
        self.assertEqual(len(result["coverage"]), 153)
        backend = result["backends"]["causilo"]
        self.assertTrue(backend["exact"]["operating_point_comparison"]["passed"])
        self.assertFalse(backend["exact"]["full_required_comparison"]["passed"])
        self.assertEqual(backend["exact"]["required_timed_tuples"], 18 * 32 * 20)
        self.assertFalse(result["full_scope_computed_gate"])
        self.assertFalse(result["goal_completion_assessed"])
        self.assertEqual(result["backends"]["kumo"]["finite_candidate_queries"], 0)
        self.assertEqual(sum(c["status"] == "absent" for c in result["coverage"]), 152)

    def test_cached_scores_are_recomputed_and_tampered_cached_oracle_is_rejected(self):
        run = shard()
        result = self.build(run)
        points = result["backends"]["causilo"]["operating_points"]
        self.assertTrue(all(p["median_normalized_l1"] == 0 for p in points))
        self.assertTrue(all(p["max_abs_residual"] == 0 for p in points))
        run["queries"][0]["oracle_values"] = [2.]
        with self.assertRaisesRegex(ValueError, "Cached oracle disagrees"):
            self.build(run)

    def test_duplicate_active_shards_are_rejected_even_with_other_run_id(self):
        first = shard()
        second = deepcopy(first)
        second["job_id"] = "another-model-fit"
        with self.assertRaisesRegex(ValueError, "Duplicate active backend/dataset"):
            self.build(first, second)

    def test_nonconverged_reference_remains_visible_and_cannot_qualify(self):
        result = self.build(shard(18, converged=False))
        backend = result["backends"]["causilo"]
        self.assertEqual(backend["full_width"]["reference_queries_attempted"], 1)
        self.assertEqual(backend["full_width"]["reference_queries_converged"], 0)
        self.assertEqual(backend["finite_candidate_queries"], 1)
        self.assertFalse(backend["full_width"]["operating_point_comparison"]["passed"])
        self.assertTrue(all(not p["qualifying"] for p in backend["operating_points"]))
        self.assertFalse(backend["full_width"]["all_reference_queries_converged"])
        self.assertFalse(backend["computed_gates"]["full_width_fidelity_has_converged_cases"])

    def test_exact_and_full_width_are_reported_separately(self):
        result = self.build(shard(), shard(18))
        points = result["backends"]["causilo"]["operating_points"]
        self.assertEqual({p["audit"] for p in points}, {"exact", "full_width"})
        for point in points:
            self.assertEqual(len(point["datasets"]), 1)
        self.assertEqual(result["backends"]["causilo"]["full_width"]["reference_queries_converged"], 1)

    def test_reference_seed_mismatch_or_forged_cached_mean_is_rejected(self):
        run = shard(18)
        run["queries"][0]["reference_history"][0]["seeds"] = [42, 43, 44]
        with self.assertRaisesRegex(ValueError, "independent seeds"):
            self.build(run)
        run = shard(18)
        run["queries"][0]["oracle_values"][0] = 9.
        with self.assertRaisesRegex(ValueError, "Cached oracle disagrees"):
            self.build(run)

    def test_full_width_reference_endpoint_tampering_is_rejected(self):
        for field, bad in (("predictions", [2.] * 3), ("baselines", [0., .1, 0.]),
                           ("residuals", [.1] * 3), ("predictions", []),
                           ("baselines", [float("nan")] * 3)):
            with self.subTest(field=field, bad=bad):
                run = shard(18)
                run["queries"][0]["reference_history"][0][field] = bad
                with self.assertRaises(ValueError):
                    self.build(run)
        run = shard(18)
        stage = run["queries"][0]["reference_history"][0]
        stage["vectors"] = [[2.] + [0.] * 10] * 3
        stage["residuals"] = [-1.] * 3  # Internally consistent, wrong reconstruction.
        with self.assertRaisesRegex(ValueError, "do not reconstruct"):
            self.build(run)

    def test_nonfinite_candidate_and_wrong_baseline_cannot_count_as_valid_coverage(self):
        for field, value in (("values", [float("nan")]), ("baseline", 10.)):
            run = shard()
            candidate = next(r for r in run["records"] if r["method"] == "permutation")
            candidate[field] = value
            result = self.build(run)
            cell = next(c for c in result["coverage"] if c["backend"] == "causilo"
                        and c["dataset"] == "dataset_0")
            self.assertEqual(cell["finite_query_count"], 0)
            self.assertEqual(len(cell["invalid_records"]), 1)
            self.assertFalse(result["backends"]["causilo"]["computed_gates"]["no_invalid_saved_records"])

    def test_failed_and_unsupported_cells_keep_their_reasons(self):
        first, second = shard(), shard(1, backend="kumo")
        first["coverage"][0].update(status="failed", reason="checkpoint missing")
        second["coverage"][1].update(status="unsupported", reason="backend input limit")
        result = self.build(first, second)
        cells = {(c["backend"], c["dataset"]): c for c in result["coverage"]}
        self.assertEqual(cells["causilo", "dataset_0"]["reason"], "checkpoint missing")
        self.assertEqual(cells["kumo", "dataset_1"]["status"], "unsupported")
        self.assertFalse(result["full_scope_computed_gate"])

    def small_build(self, runs):
        with patch("tfm_toolkit.tools.interpretation.per_prediction_feature_attribution.report.QUERIES", 2), \
                patch("tfm_toolkit.tools.interpretation.per_prediction_feature_attribution.report.REPEATS", 2):
            return self.build(*runs)

    def test_exact_timings_plus_full_width_oracles_cannot_complete_full_scope(self):
        report = self.small_build(small_full_runs(wide_oracle_only=True))
        backend = report["backends"]["causilo"]
        self.assertTrue(backend["computed_gates"]["exact_matched_fidelity_and_latency_target"])
        self.assertTrue(backend["computed_gates"]["full_width_reference_protocol_complete_on_all_33x32_queries"])
        self.assertFalse(backend["computed_gates"]["finite_candidate_on_all_51x32_queries"])
        self.assertFalse(backend["computed_gates"]["all_full_width_methods_have_complete_local_timing_coverage"])
        self.assertFalse(backend["full_scope_computed_gate"])

    def test_one_wide_candidate_per_query_does_not_replace_baselines_and_repeated_timings(self):
        report = self.small_build(small_full_runs(sparse_wide=True))
        backend = report["backends"]["causilo"]
        self.assertTrue(backend["computed_gates"]["finite_candidate_on_all_51x32_queries"])
        self.assertFalse(backend["computed_gates"]["all_full_width_methods_have_complete_local_timing_coverage"])
        self.assertFalse(backend["full_scope_computed_gate"])

    def test_complete_local_budgets_may_vary_and_nonconverged_cases_keep_cost_coverage(self):
        report = self.small_build(small_full_runs(nonconverged_index=18))
        backend = report["backends"]["causilo"]
        self.assertTrue(backend["full_scope_computed_gate"])
        self.assertFalse(backend["full_width"]["all_reference_queries_converged"])
        datasets = backend["full_width"]["dataset_local_timing_coverage"]
        self.assertEqual(len(datasets), 33)
        self.assertEqual(datasets[0]["converged_reference_queries"], 0)
        for method in datasets[0]["methods"].values():
            self.assertTrue(method["complete_timing_coverage"])
            self.assertTrue(method["complete_converged_fidelity_coverage"])
            self.assertEqual(method["complete_local_operating_points"][0]["fidelity_scored_requests"], 0)
            self.assertGreater(method["complete_local_operating_points"][0]["scored_rows"], 0)
        first = datasets[0]["methods"]["permutation"]["complete_local_operating_points"][0]
        second = datasets[1]["methods"]["permutation"]["complete_local_operating_points"][0]
        self.assertNotEqual(first["budget"], second["budget"])
        self.assertEqual(first["timed_requests"], 4)
        self.assertGreater(first["warm_single_row_p95_ms"], 0)
        self.assertFalse(report["goal_completion_assessed"])

    def test_oracle_only_phase_cannot_contain_timed_records(self):
        for declaration in ({"scope": "oracle_collection"}, {"config": {**shard()["config"], "oracle_only": True}}):
            run = shard(); run.update(declaration)
            with self.subTest(declaration=declaration), self.assertRaisesRegex(ValueError, "oracle-only"):
                self.build(run)

    def test_partial_nonconverged_reference_is_attempted_but_not_protocol_complete(self):
        report = self.build(shard(18, converged=False))
        cell = next(c for c in report["coverage"] if c["backend"] == "causilo" and c["dataset"] == "dataset_18")
        self.assertEqual(cell["reference_attempted_queries"], [0])
        self.assertEqual(cell["reference_protocol_complete_queries"], [])
        self.assertFalse(cell["oracle_evidence"][0]["reference_protocol_complete"])

    def test_missing_reference_or_oracle_cost_keeps_fidelity_but_blocks_cost_gate(self):
        for index in (0, 18):
            run = shard(index)
            result = self.build(run)
            backend = result["backends"]["causilo"]
            self.assertTrue(all(p["qualifying"] for p in backend["operating_points"]))
            self.assertFalse(backend["computed_gates"]["oracle_cost_evidence_complete_on_all_51x32_queries"])
            cell = next(c for c in result["coverage"] if c["backend"] == "causilo" and c["dataset"] == f"dataset_{index}")
            self.assertFalse(cell["oracle_evidence"][0]["oracle_cost_evidence_complete"])
        run = shard(18)
        run["queries"][0]["oracle_cost"] = {"requests": 3, "scored_rows": 32, "elapsed_seconds": .1}
        result = self.build(run)
        cell = next(c for c in result["coverage"] if c["backend"] == "causilo" and c["dataset"] == "dataset_18")
        self.assertEqual(cell["complete_oracle_cost_queries"], [])
        self.assertTrue(cell["oracle_evidence"][0]["verified"])

    def test_completed_cost_evidence_requires_positive_counts_and_finite_elapsed(self):
        for field, value in (("requests", 0), ("requests", True), ("requests", 1.),
                             ("scored_rows", 0), ("elapsed_seconds", 0.),
                             ("elapsed_seconds", float("nan"))):
            run = shard()
            cost = {"requests": 3, "scored_rows": 32, "elapsed_seconds": .1}
            cost[field] = value
            run["queries"][0]["oracle_cost"] = cost
            result = self.build(run)
            cell = next(c for c in result["coverage"] if c["backend"] == "causilo" and c["dataset"] == "dataset_0")
            self.assertFalse(cell["oracle_evidence"][0]["oracle_cost_evidence_complete"])
            self.assertTrue(all(p["qualifying"] for p in result["backends"]["causilo"]["operating_points"]))
        run = shard(18)
        run["queries"][0]["oracle_cost"] = {"requests": 3, "scored_rows": 32, "elapsed_seconds": .1}
        run["queries"][0]["reference_history"][0].update(requests=0, scored_rows=32, elapsed_seconds=.1)
        result = self.build(run)
        cell = next(c for c in result["coverage"] if c["backend"] == "causilo" and c["dataset"] == "dataset_18")
        self.assertTrue(cell["oracle_evidence"][0]["reference_protocol_complete"])
        self.assertFalse(cell["oracle_evidence"][0]["reference_cost_evidence_complete"])

    def test_positive_live_counts_are_required_and_nonconverged_baseline_is_anchored(self):
        for field, value in (("requests", 0), ("scored_rows", 0), ("requests", 1.0), ("elapsed_ms", 0.)):
            run = shard()
            next(r for r in run["records"] if r["method"] == "permutation")[field] = value
            result = self.build(run)
            cell = next(c for c in result["coverage"] if c["backend"] == "causilo" and c["dataset"] == "dataset_0")
            self.assertEqual(cell["finite_query_count"], 0)
            self.assertTrue(cell["invalid_records"])
        run = shard(18, converged=False)
        next(r for r in run["records"] if r["method"] == "permutation")["baseline"] = .5
        result = self.build(run)
        cell = next(c for c in result["coverage"] if c["backend"] == "causilo" and c["dataset"] == "dataset_18")
        self.assertEqual(cell["finite_query_count"], 0)
        self.assertIn("baseline", cell["invalid_records"][0]["reason"])

    def test_actual_parity_and_optional_phase_totals_are_preserved(self):
        run = shard()
        query = run["queries"][0]
        query["game_parity"] = {"requests": 2, "scored_rows": 16, "native_requests": 3,
                                "native_scored_rows": 768, "elapsed_seconds": .2}
        query["initial_prediction_cost"] = {"requests": 1, "scored_rows": 256, "elapsed_seconds": .01}
        query["repeated_query_parity_cost"] = {"requests": 8, "scored_rows": 2048, "elapsed_seconds": .08}
        endpoint = {"requests": 17, "scored_rows": 4096, "elapsed_seconds": .5,
                    "scope": "wrapper_prediction_requests_and_rows; fit_internal_passes_excluded"}
        run["coverage"][0]["attribution_endpoint_totals"] = endpoint
        run["warmups"] = [{"dataset": "dataset_0", "status": "completed", "requests": 2,
            "scored_rows": 512, "elapsed_ms": 10., "game_requests": 1, "game_scored_rows": 32,
            "attribution_ms": 8.}, {"dataset": "dataset_0", "status": "failed", "requests": 1,
            "scored_rows": 256, "elapsed_ms": 2., "game_requests": None, "game_scored_rows": None,
            "attribution_ms": None}]
        result = self.build(run)
        cell = next(c for c in result["coverage"] if c["backend"] == "causilo" and c["dataset"] == "dataset_0")
        self.assertEqual(cell["parity_cost"], {"requests": 3, "scored_rows": 768, "elapsed_seconds": .2,
                                              "game_requests": 2, "game_scored_rows": 16})
        self.assertEqual(cell["initial_prediction_cost"], query["initial_prediction_cost"])
        self.assertEqual(cell["repeated_query_parity_cost"], query["repeated_query_parity_cost"])
        self.assertEqual(cell["attribution_endpoint_totals"], endpoint)
        self.assertEqual(cell["warmup_cost"]["requests"], 3)
        self.assertEqual(cell["warmup_cost"]["scored_rows"], 768)
        self.assertEqual(cell["warmup_cost"]["completed_warmups"], 1)
        self.assertEqual(cell["warmup_cost"]["failed_warmups"], 1)
        self.assertEqual(cell["warmup_cost"]["elapsed_ms"], 12.)
        self.assertEqual(cell["warmup_cost"]["game_requests"], 1)

    def test_cli_writes_reproducible_input_hash_and_explicit_manual_audit(self):
        with tempfile.TemporaryDirectory() as directory:
            source, output = Path(directory) / "run.json", Path(directory) / "report.json"
            source.write_text(json.dumps(shard()))
            with patch("sys.argv", ["report", "--input", str(source), "--manifest", "pinned.csv",
                                     "--output", str(output)]), \
                    patch("tfm_toolkit.tools.interpretation.per_prediction_feature_attribution.report.manifest",
                          return_value=deepcopy(ROWS)):
                main()
            saved = json.loads(output.read_text())
            self.assertEqual(len(saved["source_files"][0]["sha256"]), 64)
            self.assertEqual(saved["source_files"][0]["path"], str(source.resolve()))
            self.assertEqual(saved["acceptance"], "not_claimed_manual_audit_required")
            self.assertEqual(len(saved["coverage"]), 153)


if __name__ == "__main__":
    unittest.main()
