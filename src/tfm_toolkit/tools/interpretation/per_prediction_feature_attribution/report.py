"""Recompute attribution evidence and retain the complete 153-cell inventory.

This report validates saved numerical evidence, not the authenticity of runtime,
checkpoint, hardware or source receipts. Its computed gates cannot declare the
project Goal complete. Exact and full-width fidelity remain separate.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from . import _exact_values
from .benchmark import BUDGETS, metrics
from .evaluation import (REFERENCE_BUDGETS, REFERENCE_SEEDS, compare,
                         operating_points, reference_agreement)
from .workload import manifest

BACKENDS = ("causilo", "kumo", "tabpfn")
QUERIES = 32
REPEATS = 20


def _vector(value, width, label):
    values = np.asarray(value, dtype=float)
    if values.shape != (width,) or not np.isfinite(values).all():
        raise ValueError(f"{label} must contain {width} finite values.")
    return values


def _cost_complete(cost):
    if not isinstance(cost, dict):
        return False
    for field in ("requests", "scored_rows"):
        value = cost.get(field)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            return False
    elapsed = cost.get("elapsed_seconds")
    return (isinstance(elapsed, (int, float)) and not isinstance(elapsed, bool)
            and np.isfinite(elapsed) and elapsed > 0)


def _accumulate_cost(cell, label, cost, *, prefer_native=False):
    if not isinstance(cost, dict):
        return
    totals = cell.setdefault(label, {})
    for field in ("requests", "scored_rows", "elapsed_seconds"):
        source = f"native_{field}" if prefer_native and f"native_{field}" in cost else field
        value = cost.get(source)
        valid = (isinstance(value, (int, float)) and not isinstance(value, bool)
                 and np.isfinite(value) and value >= 0)
        if field != "elapsed_seconds":
            valid = valid and isinstance(value, int)
        if valid:
            totals[field] = totals.get(field, 0) + value
    if prefer_native:
        for field in ("requests", "scored_rows"):
            value = cost.get(f"game_{field}", cost.get(field))
            if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                totals[f"game_{field}"] = totals.get(f"game_{field}", 0) + value


def _check_cached_oracle(query, expected):
    cached = query.get("oracle_values")
    if cached is not None:
        if expected is None:
            raise ValueError("Cached oracle claims fidelity without a converged reference.")
        values = _vector(cached, len(expected), "Cached oracle")
        if not np.allclose(values, expected, rtol=1e-8, atol=1e-10):
            raise ValueError("Cached oracle disagrees with recomputed saved evidence.")


def _oracle(query, width):
    if width <= 10:
        if query.get("coalition_values") is None:
            return None, {"verified": False, "reason": "missing_exact_coalition_table"}
        table = _vector(query["coalition_values"], 2**width, "Exact coalition table")
        expected = _exact_values(table, width)
        _check_cached_oracle(query, expected)
        if not np.isclose(float(query["prediction"]), table[-1], rtol=1e-5, atol=1e-6):
            raise ValueError("Exact full coalition differs from the saved original prediction.")
        return expected, {"verified": True, "baseline": float(table[0]),
                          "coalition_table_sha256": hashlib.sha256(
                              table.astype("<f8").tobytes()).hexdigest()}
    history = query.get("reference_history") or []
    recomputed = []
    expected = None
    baseline = None
    reference_cost_complete = True
    original = float(query["prediction"])
    if not np.isfinite(original):
        raise ValueError("Saved original prediction must be finite.")
    for position, stage in enumerate(history):
        if (position >= len(REFERENCE_BUDGETS)
                or stage.get("budget") != REFERENCE_BUDGETS[position]
                or tuple(stage.get("seeds", ())) != REFERENCE_SEEDS):
            raise ValueError("Reference history must use the predeclared budgets and independent seeds.")
        vectors = [_vector(v, width, "Reference vector") for v in stage.get("vectors", [])]
        if len(vectors) != len(REFERENCE_SEEDS):
            raise ValueError("Reference history is missing independent seeded vectors.")
        endpoints = {}
        for field in ("predictions", "baselines", "residuals"):
            endpoints[field] = _vector(stage.get(field, []), len(REFERENCE_SEEDS),
                                       f"Reference {field}")
        if not np.allclose(endpoints["predictions"], original, rtol=1e-5, atol=1e-6):
            raise ValueError("Reference predictions differ from the saved original prediction.")
        if baseline is None:
            baseline = float(endpoints["baselines"][0])
        if not np.allclose(endpoints["baselines"], baseline, rtol=1e-5, atol=1e-6):
            raise ValueError("Reference baselines differ across seeded masking games.")
        residuals = endpoints["predictions"] - endpoints["baselines"] - np.sum(vectors, axis=1)
        if not np.allclose(endpoints["residuals"], residuals, rtol=1e-5, atol=1e-8):
            raise ValueError("Reference residuals disagree with saved endpoints and vectors.")
        if not np.allclose(residuals, 0., rtol=0., atol=1e-6 + 1e-5 * abs(original)):
            raise ValueError("Reference vectors do not reconstruct the original prediction.")
        stage_cost_complete = _cost_complete(stage)
        reference_cost_complete = reference_cost_complete and stage_cost_complete
        agreement = reference_agreement(vectors)
        recomputed.append({"budget": stage["budget"], "seeds": list(REFERENCE_SEEDS),
                           "cost_evidence_complete": stage_cost_complete, **agreement})
        if agreement["converged"]:
            expected = np.mean(vectors, axis=0)
            break
    _check_cached_oracle(query, expected)
    return expected, {"verified": expected is not None,
                      "reference_attempted": bool(history), "history": recomputed,
                      "reference_protocol_complete": expected is not None or len(recomputed) == len(REFERENCE_BUDGETS),
                      "reference_cost_evidence_complete": bool(recomputed) and reference_cost_complete,
                      **({"baseline": baseline} if baseline is not None else {}),
                      "reason": None if expected is not None else "missing_or_nonconverged_reference"}


def _position(value, label, upper=None):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0 or (upper is not None and value >= upper):
        raise ValueError(f"Invalid {label}: {value!r}.")
    return value


def _measurements(cells, key):
    values = []
    for cell in cells:
        value = cell.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool) and np.isfinite(value) and value >= 0:
            values.append(value)
    return values


def _active_datasets(run):
    selected = run.get("config", {}).get("dataset")
    active = set(selected or [])
    for item in run.get("coverage", []):
        if item.get("status") not in ("not_selected", "not_run", "absent"):
            active.add(item["dataset"])
        elif selected is None and item.get("status") == "not_run":
            active.add(item["dataset"])
    for field in ("queries", "records", "method_failures", "warmups"):
        active.update(item["dataset"] for item in run.get(field, []))
    return active


def _full_width_local_coverage(cells, records):
    required = {(query, repeat) for query in range(QUERIES) for repeat in range(REPEATS)}
    groups = {}
    for record in records:
        if record["audit"] == "full_width" and record["repeat"] < REPEATS:
            key = record["backend"], record["dataset"], record["method"], record["budget"]
            groups.setdefault(key, []).append(record)
    output = []
    for cell in cells:
        converged = set(cell["verified_oracle_queries"])
        methods = {}
        for method in ("permutation", "shap", "shapiq"):
            points = []
            for (backend, dataset, selected_method, budget), rows in groups.items():
                if (backend, dataset, selected_method) != (cell["backend"], cell["dataset"], method):
                    continue
                if {(r["query"], r["repeat"]) for r in rows} != required:
                    continue
                scored = [r for r in rows if r["query"] in converged
                          and r.get("reference_converged") and all(field in r for field in
                              ("normalized_l1", "absolute_l1", "top3_ndcg"))]
                points.append({"budget": budget, "timed_requests": len(rows),
                    "fidelity_scored_requests": len(scored),
                    "required_fidelity_scored_requests": len(converged) * REPEATS,
                    "fidelity_complete_on_converged_queries": len(scored) == len(converged) * REPEATS,
                    "warm_single_row_p95_ms": float(np.percentile([r["elapsed_ms"] for r in rows], 95)),
                    "requests": sum(r["requests"] for r in rows),
                    "scored_rows": sum(r["scored_rows"] for r in rows)})
            methods[method] = {"complete_local_operating_points": sorted(points, key=lambda p: p["budget"]),
                "complete_timing_coverage": bool(points),
                "complete_converged_fidelity_coverage": any(p["fidelity_complete_on_converged_queries"] for p in points)}
        output.append({"dataset": cell["dataset"], "required_timed_tuples_per_method": len(required),
                       "converged_reference_queries": len(converged), "methods": methods})
    return output


def build_report(runs, manifest_path=None):
    """Combine disjoint fitted dataset/backend shards and recompute all scores."""
    rows = manifest(manifest_path)
    by_name = {row["dataset_name"]: row for row in rows}
    if len(by_name) != 51 or sum(int(r["num_features"]) <= 10 for r in rows) != 18:
        raise ValueError("Report requires the pinned 51-dataset/18-exact manifest.")
    cells = {(backend, name): {"backend": backend, "dataset": name,
             "task_id": int(row["task_id_str"]), "original_features": int(row["num_features"]),
             "audit": "exact" if int(row["num_features"]) <= 10 else "full_width",
             "status": "absent", "finite_candidate_queries": [], "verified_oracle_queries": [],
             "reference_attempted_queries": [], "reference_protocol_complete_queries": [],
             "complete_oracle_cost_queries": [], "invalid_records": [], "method_failures": []}
             for backend in BACKENDS for name, row in by_name.items()}
    active_cells, query_keys, timing_keys = set(), set(), set()
    scored_records, verified_queries, input_receipts = [], {}, []
    for shard, run in enumerate(runs):
        backend = run.get("config", {}).get("backend")
        if backend not in BACKENDS:
            raise ValueError("Each input must identify a supported backend in config.backend.")
        if (run.get("config", {}).get("oracle_only") is True or run.get("scope") == "oracle_collection") and run.get("records"):
            raise ValueError("Declared oracle-only shards cannot contain timed records.")
        active = _active_datasets(run)
        if active - set(by_name):
            raise ValueError("Shard contains a dataset outside the pinned manifest.")
        for name in active:
            key = backend, name
            if key in active_cells:
                raise ValueError(f"Duplicate active backend/dataset shard: {backend}/{name}.")
            active_cells.add(key)
            cell = cells[key]
            cell["status"] = "missing_coverage_record"
            cell["shard"] = shard
        for item in run.get("coverage", []):
            name = item["dataset"]
            if name not in by_name:
                raise ValueError("Coverage contains a dataset outside the pinned manifest.")
            if name in active:
                # Preserve setup, memory, model, split and failure receipts,
                # without treating their presence as independent verification.
                saved_fields = ("status", "queries_completed", "model_setup_seconds", "model", "data",
                                "reason", "game_parity", "process_peak_rss_kib", "peak_cuda_bytes",
                                "attribution_endpoint_totals")
                cells[backend, name].update({k: item[k] for k in saved_fields if k in item})
        input_receipts.append({"shard": shard, "backend": backend, "scope": run.get("scope"),
                               "commit": run.get("commit"), "job_id": run.get("job_id"),
                               "device": run.get("device"), "versions": run.get("versions"),
                               "source": run.get("source"), "execution_target": run.get("execution_target"),
                               "request_id": run.get("request_id"), "identity_verification": run.get("identity_verification"),
                               "config": run.get("config")})
        for query in run.get("queries", []):
            name = query["dataset"]
            position = _position(query["query"], "query", QUERIES)
            key = backend, name, position
            if key in query_keys:
                raise ValueError("Duplicate saved query evidence.")
            query_keys.add(key)
            cell = cells[backend, name]
            expected, evidence = _oracle(query, cell["original_features"])
            prediction = float(query["prediction"])
            if not np.isfinite(prediction):
                raise ValueError("Saved original prediction must be finite.")
            evidence["oracle_cost_evidence_complete"] = (_cost_complete(query.get("oracle_cost"))
                and (cell["audit"] == "exact" or evidence.get("reference_cost_evidence_complete", False)))
            verified_queries[key] = (expected, prediction, evidence)
            if evidence["verified"]:
                cell["verified_oracle_queries"].append(position)
            if evidence.get("reference_attempted"):
                cell["reference_attempted_queries"].append(position)
            if evidence.get("reference_protocol_complete"):
                cell["reference_protocol_complete_queries"].append(position)
            if evidence["oracle_cost_evidence_complete"]:
                cell["complete_oracle_cost_queries"].append(position)
            cell.setdefault("oracle_evidence", []).append({"query": position, **evidence})
            for cost_name in ("oracle_cost", "initial_prediction_cost", "repeated_query_parity_cost"):
                _accumulate_cost(cell, cost_name, query.get(cost_name))
            _accumulate_cost(cell, "parity_cost", query.get("game_parity"), prefer_native=True)
        for failure in run.get("method_failures", []):
            cells[backend, failure["dataset"]]["method_failures"].append(failure)
        for warmup in run.get("warmups", []):
            cell = cells[backend, warmup["dataset"]]
            totals = cell.setdefault("warmup_cost", {"warmup_attempts": 0, "completed_warmups": 0, "failed_warmups": 0})
            totals["warmup_attempts"] += 1
            if warmup.get("status") in ("completed", "failed"):
                totals[f"{warmup['status']}_warmups"] += 1
            _accumulate_cost(cell, "warmup_cost", warmup)
            for field in ("elapsed_ms", "game_requests", "game_scored_rows", "attribution_ms"):
                value = warmup.get(field)
                if isinstance(value, (int, float)) and not isinstance(value, bool) and np.isfinite(value) and value >= 0:
                    totals[field] = totals.get(field, 0) + value
        for record in run.get("records", []):
            name = record["dataset"]
            if record.get("backend") != backend:
                raise ValueError("Record backend does not match its fitted shard.")
            position = _position(record["query"], "query", QUERIES)
            repeat = _position(record["repeat"], "repeat")
            key = backend, name, position, repeat, record["method"], record["budget"]
            if key in timing_keys:
                raise ValueError("Duplicate timed request evidence.")
            timing_keys.add(key)
            cell = cells[backend, name]
            if record.get("audit") != cell["audit"]:
                raise ValueError("Record audit does not match the manifest's original feature count.")
            clean = {k: record[k] for k in ("dataset", "backend", "query", "repeat", "method", "budget")}
            clean["audit"] = cell["audit"]
            try:
                budget = _position(record["budget"], "budget")
                width = cell["original_features"]
                if budget not in set(BUDGETS + (2 * width + 1, 20 * width, 2 * (width + 1))):
                    raise ValueError("Timed budget is outside the predeclared grid.")
                values = _vector(record["values"], cell["original_features"], "Attribution")
                baseline, prediction, elapsed = (float(record[k]) for k in ("baseline", "prediction", "elapsed_ms"))
                if not np.isfinite([baseline, prediction, elapsed]).all() or elapsed <= 0:
                    raise ValueError("Prediction, baseline and positive elapsed time must be finite.")
                clean.update(baseline=baseline, prediction=prediction, elapsed_ms=elapsed,
                             requests=_position(record["requests"], "request count"),
                             scored_rows=_position(record["scored_rows"], "scored-row count"),
                             residual=float(prediction - baseline - values.sum()))
                if clean["requests"] <= 0 or clean["scored_rows"] <= 0:
                    raise ValueError("Live requests and scored rows must be positive integers.")
                if not np.isfinite(clean["residual"]):
                    raise ValueError("Attribution reconstruction residual must be finite.")
                query_evidence = verified_queries.get((backend, name, position))
                if query_evidence is not None:
                    expected, original, evidence = query_evidence
                    if not np.isclose(prediction, original, rtol=1e-5, atol=1e-6):
                        raise ValueError("Timed request uses another original prediction.")
                    clean["reference_converged"] = expected is not None
                    if ("baseline" in evidence and not np.isclose(
                            baseline, evidence["baseline"], rtol=1e-5, atol=1e-6)):
                        raise ValueError("Timed request baseline differs from the verified masking game.")
                    if expected is not None:
                        clean.update(metrics(values, expected, original, baseline))
                else:
                    clean["reference_converged"] = False
                scored_records.append(clean)
                if record["method"] == "permutation":
                    cell["finite_candidate_queries"].append(position)
            except (KeyError, TypeError, ValueError) as error:
                cell["invalid_records"].append({"query": position, "repeat": repeat,
                                                "method": record["method"], "reason": str(error)})
    points = operating_points(scored_records)
    exact_names = [name for name, row in by_name.items() if int(row["num_features"]) <= 10]
    required = [(name, query, repeat) for name in exact_names
                for query in range(QUERIES) for repeat in range(REPEATS)]
    # Fixed first 20 repeats form the predeclared matched comparison. Extra
    # repeats remain in the descriptive operating points above.
    acceptance_points = operating_points([r for r in scored_records if r["repeat"] < REPEATS])
    backends = {}
    for backend in BACKENDS:
        selected = [cells[backend, name] for name in by_name]
        for cell in selected:
            for field in ("finite_candidate_queries", "verified_oracle_queries", "reference_attempted_queries",
                          "reference_protocol_complete_queries", "complete_oracle_cost_queries"):
                cell[field] = sorted(set(cell[field]))
            cell["finite_query_count"] = len(cell["finite_candidate_queries"])
            cell["verified_oracle_query_count"] = len(cell["verified_oracle_queries"])
        exact = [c for c in selected if c["audit"] == "exact"]
        wide = [c for c in selected if c["audit"] == "full_width"]
        wide_coverage = _full_width_local_coverage(wide, scored_records)
        setup = _measurements(selected, "model_setup_seconds")
        cuda = _measurements(selected, "peak_cuda_bytes")
        rss = _measurements(selected, "process_peak_rss_kib")
        full_comparison = compare(acceptance_points, backend, required_coverage=required, audit="exact")
        gates = {"all_51_cells_present": all((backend, c["dataset"]) in active_cells for c in selected),
                 "all_51_datasets_completed": all(c["status"] in ("completed", "completed_with_method_failures") for c in selected),
                 "finite_candidate_on_all_51x32_queries": all(c["finite_query_count"] == QUERIES for c in selected),
                 "verified_exact_on_all_18x32_queries": all(c["verified_oracle_query_count"] == QUERIES for c in exact),
                 "full_width_reference_attempted_on_all_33x32_queries": all(len(c["reference_attempted_queries"]) == QUERIES for c in wide),
                 "full_width_reference_protocol_complete_on_all_33x32_queries": all(len(c["reference_protocol_complete_queries"]) == QUERIES for c in wide),
                 "oracle_cost_evidence_complete_on_all_51x32_queries": all(len(c["complete_oracle_cost_queries"]) == QUERIES for c in selected),
                 "all_full_width_methods_have_complete_local_timing_coverage": all(
                     method["complete_timing_coverage"] for dataset in wide_coverage for method in dataset["methods"].values()),
                 "full_width_fidelity_scored_on_all_converged_queries": all(
                     method["complete_converged_fidelity_coverage"] for dataset in wide_coverage for method in dataset["methods"].values()),
                 "full_width_fidelity_has_converged_cases": any(c["verified_oracle_query_count"] for c in wide),
                 "both_exact_baselines_have_full_timing_coverage": all(
                     any(p["backend"] == backend and p["audit"] == "exact" and p["method"] == method
                         and p["coverage"] == sorted(required) for p in acceptance_points)
                     for method in ("shap", "shapiq")),
                 "exact_matched_fidelity_and_latency_target": full_comparison["passed"],
                 "no_invalid_saved_records": not any(c["invalid_records"] for c in selected)}
        backends[backend] = {"computed_gates": gates, "full_scope_computed_gate": all(gates.values()),
                             "missing_evidence": [name for name, passed in gates.items() if not passed],
                             "exact": {"operating_point_comparison": compare(points, backend, audit="exact"),
                                       "full_required_comparison": full_comparison,
                                       "required_timed_tuples": len(required)},
                             "full_width": {"operating_point_comparison": compare(points, backend, audit="full_width"),
                                            "all_reference_queries_converged": all(c["verified_oracle_query_count"] == QUERIES for c in wide),
                                            "reference_queries_converged": sum(c["verified_oracle_query_count"] for c in wide),
                                            "reference_queries_attempted": sum(len(c["reference_attempted_queries"]) for c in wide),
                                            "reference_protocols_completed": sum(len(c["reference_protocol_complete_queries"]) for c in wide),
                                            "dataset_local_timing_coverage": wide_coverage,
                                            "convergence_fraction_of_required_queries": sum(c["verified_oracle_query_count"] for c in wide) / (len(wide) * QUERIES),
                                            "required_reference_queries": len(wide) * QUERIES},
                             "finite_candidate_queries": sum(c["finite_query_count"] for c in selected),
                             "required_candidate_queries": 51 * QUERIES,
                             "setup_memory": {"datasets_with_setup_measurement": len(setup),
                                              "model_setup_seconds_total": sum(setup),
                                              "max_peak_cuda_bytes": max(cuda, default=None),
                                              "max_process_peak_rss_kib": max(rss, default=None)},
                             "operating_points": [p for p in points if p["backend"] == backend]}
    return {"schema_version": 1, "coverage": list(cells.values()), "backends": backends,
            "primary_aggregation": {"normalized_l1": "median of dataset medians",
                                    "top3_ndcg": "mean of dataset means"},
            "full_scope_computed_gate": all(r["full_scope_computed_gate"] for r in backends.values()),
            "acceptance": "not_claimed_manual_audit_required", "goal_completion_assessed": False,
            "manual_audit_required": ["runtime and execution-mode receipts", "actual checkpoint provenance",
                                      "paired hardware and timing receipts", "source commit and clean snapshot receipts",
                                      "synthetic exact-game fixtures", "dataset/model usage and publication permissions"],
            "acceptance_repeats": list(range(REPEATS)), "shards": input_receipts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", nargs="+", action="extend", required=True)
    parser.add_argument("--manifest")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        parser.error("Output exists; choose a new report path.")
    sources, runs = [], []
    for name in args.input:
        data = Path(name).read_bytes()
        runs.append(json.loads(data))
        sources.append({"path": str(Path(name).resolve()), "sha256": hashlib.sha256(data).hexdigest()})
    report = build_report(runs, args.manifest)
    report["source_files"] = sources
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False, default=str) + "\n")
    print(f"Saved 153-cell report; full-scope computed gate={report['full_scope_computed_gate']}; manual audit required.")


if __name__ == "__main__":
    main()
