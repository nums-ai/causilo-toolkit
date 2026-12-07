"""Run the frozen attribution workload on an allocated remote backend.

Defaults retain the complete 51-dataset scope. Smaller runs are explicitly pilots.
Every method uses one fitted model, donor table and scalar game per query.
Oracle-only mode collects replay evidence without warmups or timed methods.
"""

import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import resource
from time import perf_counter

import numpy as np
import pandas as pd

from tfm_toolkit.backends.attribution import prepare_attribution_backend
from . import ExactShapley, PermutationShapley, validate_batch_game
from .benchmark import BUDGETS, metrics, run_method
from .evaluation import REFERENCE_SEEDS, REFERENCE_BUDGETS, reference_agreement
from .workload import manifest, load_task
from .execution import verify_source, execution_identity
from .journal import EventJournal


def save(path, payload):
    """Retain every completed row and failure before moving to the next dataset."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False, default=str))
    temporary.replace(path)


def reference(predict, background, query, batch_size, *, expected_prediction=None, cost_counter=None):
    history = []
    for budget in REFERENCE_BUDGETS:
        initial_requests = cost_counter.requests if cost_counter else 0
        initial_rows = cost_counter.scored_rows if cost_counter else 0
        start = perf_counter()
        explanations = [PermutationShapley(predict, background,
                    permutations=max(1, budget // (2 * (len(background.columns) + 1))),
                    seed=seed, batch_size=batch_size).explain(query, expected_prediction=expected_prediction)
                   for seed in REFERENCE_SEEDS]
        vectors = [r.values.to_numpy() for r in explanations]
        agreement = reference_agreement(vectors)
        history.append({"budget": budget, "seeds": REFERENCE_SEEDS,
                        "vectors": [v.tolist() for v in vectors],
                        "baselines": [r.baseline for r in explanations],
                        "predictions": [r.prediction for r in explanations],
                        "residuals": [r.residual for r in explanations],
                        "requests": cost_counter.requests - initial_requests if cost_counter else sum(r.requests for r in explanations),
                        "scored_rows": cost_counter.scored_rows - initial_rows if cost_counter else sum(r.scored_rows for r in explanations),
                        "game_requests": sum(r.requests for r in explanations),
                        "game_scored_rows": sum(r.scored_rows for r in explanations),
                        "elapsed_seconds": perf_counter() - start, **agreement})
        if agreement["converged"]:
            return np.mean(vectors, axis=0), history
    return None, history


SCHEDULE_VERSION = "interleaved_rounds_v1"
SCHEDULE_POLICY = {
    "version": SCHEDULE_VERSION,
    "rule": "all_fresh_request_warmups_then_seeded_interleaved_rounds",
    "attribution_seed": "42+repeat; warmup=42",
    "scheduling_seed": "42+query_position",
    "failure_policy": "disable_point_after_first_failure; retain_other_points",
    "ordinal_scope": "planned_warmups_then_round_positions; failures_leave_gaps",
}


def request_schedule(n_features, budgets, repeats, *, seed=42):
    """Predeclare a reproducible ordering without changing estimator seeds."""
    points, excluded = [], []
    for method in ("permutation", "no_reuse", "shap", "shapiq"):
        for budget in budgets:
            point = {"method": method, "budget": budget}
            if method in ("permutation", "no_reuse") and budget < 2 * (n_features + 1):
                excluded.append(point)
            else:
                points.append(point)
    rng = np.random.default_rng(seed)
    return {"version": SCHEDULE_VERSION, "seed": seed, "points": points,
            "excluded_points": excluded,
            "warmup_order": rng.permutation(len(points)).tolist(),
            "rounds": [rng.permutation(len(points)).tolist() for _ in range(repeats)]}


def _request(prepared, original_scalar, donors, query, point, batch_size, seed, prediction, receipt):
    """Identical fresh request and accounting for both warmup and timed phases."""
    initial_requests, initial_rows = prepared.requests, prepared.scored_rows
    receipt.update(status="started", binding_ms=None, binding_requests=None, binding_scored_rows=None,
                   game_requests=None, game_scored_rows=None, attribution_ms=None)
    phase, request_end = "binding", None
    start = perf_counter()
    try:
        scalar = prepared.scalar_for(query)
        if scalar.class_index != original_scalar.class_index:
            raise ValueError("Class binding changed between warm requests.")
        receipt.update(binding_ms=(perf_counter() - start) * 1000,
                       binding_requests=prepared.requests - initial_requests,
                       binding_scored_rows=prepared.scored_rows - initial_rows)
        phase = "attribution"
        values, baseline, requests, rows, elapsed = run_method(
            scalar, donors, query, point["method"], point["budget"], batch_size, seed,
            expected_prediction=prediction)
        request_end = perf_counter()
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite attribution")
        receipt.update(status="completed", game_requests=requests, game_scored_rows=rows,
                       attribution_ms=elapsed * 1000)
        return values, baseline
    except BaseException as error:
        receipt.update(status="failed", failure_phase=phase, reason=f"{type(error).__name__}: {error}")
        raise
    finally:
        receipt.update(requests=prepared.requests - initial_requests,
                       scored_rows=prepared.scored_rows - initial_rows,
                       elapsed_ms=((request_end if request_end is not None else perf_counter()) - start) * 1000)
        if receipt["binding_ms"] is None:
            receipt.update(binding_ms=receipt["elapsed_ms"], binding_requests=receipt["requests"],
                           binding_scored_rows=receipt["scored_rows"])


def _event(journal, kind, data):
    if journal is not None:
        journal.append(kind, data)


def run_dataset(row, args, payload, *, journal=None):
    import torch
    torch.cuda.reset_peak_memory_stats()
    status = next(r for r in payload["coverage"] if r["dataset"] == row["dataset_name"])
    status["status"] = "started"
    _event(journal, "dataset_start", status)
    save(Path(args.output), payload)
    prepared, endpoint_start = None, None
    endpoint_requests = endpoint_rows = 0
    try:
        X, y, donors, queries, metadata = load_task(row, cache_directory=args.cache)
        status["data"] = metadata
        task = "regression" if row["problem_type"] == "regression" else "classification"
        start = perf_counter()
        prepared = prepare_attribution_backend(args.backend, task, X, y,
                     device="cuda", seed=42, **args.resolved_backend_options[task])
        status["model_setup_seconds"] = perf_counter() - start
        status["model"] = prepared.provenance
        _event(journal, "dataset_fit", status)
        endpoint_start = perf_counter()
        endpoint_requests, endpoint_rows = prepared.requests, prepared.scored_rows
        n = len(X.columns)
        budgets = sorted(set(BUDGETS + (2 * n + 1, 20 * n, 2 * (n + 1))))
        for position in range(args.queries):
            query = queries.iloc[[position]]
            initial_requests, initial_rows = prepared.requests, prepared.scored_rows
            bind_start = perf_counter()
            scalar = prepared.scalar_for(query)
            prediction = float(scalar(query).iloc[0])
            binding_seconds = perf_counter() - bind_start
            initial_prediction_cost = {"requests": prepared.requests - initial_requests,
                                       "scored_rows": prepared.scored_rows - initial_rows,
                                       "elapsed_seconds": binding_seconds}
            # Test the selected dispatch mode, including singleton-only execution.
            repeated_requests, repeated_rows_count = prepared.requests, prepared.scored_rows
            repeated_start = perf_counter()
            repeated_rows = pd.concat([query] * 8, ignore_index=True)
            repeated = np.concatenate([scalar(repeated_rows.iloc[first:first + args.batch_size]).to_numpy()
                                       for first in range(0, len(repeated_rows), args.batch_size)])
            repeated_query_parity_cost = {"requests": prepared.requests - repeated_requests,
                                          "scored_rows": prepared.scored_rows - repeated_rows_count,
                                          "elapsed_seconds": perf_counter() - repeated_start}
            parity = float(np.max(np.abs(repeated - prediction)))
            if not np.allclose(repeated, prediction, rtol=1e-5, atol=1e-6):
                raise ValueError(f"Singleton/batch prediction mismatch: {parity}")
            parity_requests, parity_rows = prepared.requests, prepared.scored_rows
            parity_start = perf_counter()
            game_parity = validate_batch_game(scalar, donors, query, batch_size=args.batch_size)
            game_parity.update(native_requests=prepared.requests - parity_requests,
                               native_scored_rows=prepared.scored_rows - parity_rows,
                               elapsed_seconds=perf_counter() - parity_start)
            status.setdefault("game_parity", []).append({"query": position, **game_parity})
            if not game_parity["passed"]:
                raise ValueError(f"Mixed-mask batching changes the game: {game_parity['max_absolute_error']}")
            if n <= 10:
                oracle_requests, oracle_rows = prepared.requests, prepared.scored_rows
                oracle_start = perf_counter()
                oracle = ExactShapley(scalar, donors, batch_size=args.batch_size).explain(query, expected_prediction=prediction)
                if not np.isclose(oracle.prediction, prediction, rtol=1e-5, atol=1e-6):
                    raise ValueError("Full-coalition prediction differs from the returned prediction.")
                expected, history = oracle.values.to_numpy(), None
                oracle_cost = {"requests": prepared.requests - oracle_requests,
                               "scored_rows": prepared.scored_rows - oracle_rows,
                               "game_requests": oracle.requests, "game_scored_rows": oracle.scored_rows,
                               "elapsed_seconds": perf_counter() - oracle_start}
            else:
                expected, history = reference(scalar, donors, query, args.batch_size, expected_prediction=prediction, cost_counter=prepared)
                oracle_cost = {k: sum(stage[k] for stage in history)
                               for k in ("requests", "scored_rows", "elapsed_seconds")}
            query_record = {"dataset": row["dataset_name"], "query": position,
                            "class_index": scalar.class_index, "class_label": scalar.class_label,
                            "prediction": prediction, "binding_seconds": binding_seconds,
                            "initial_prediction_cost": initial_prediction_cost,
                            "repeated_query_parity_cost": repeated_query_parity_cost,
                            "batch_parity_max_error": parity, "reference_history": history,
                            "game_parity": game_parity,
                            "oracle_cost": oracle_cost,
                            "reference_converged": expected is not None,
                            "coalition_values": list(oracle.coalition_values) if n <= 10 else None,
                            "oracle_values": expected.tolist() if expected is not None else None}
            schedule = None if getattr(args, "oracle_only", False) else request_schedule(
                n, budgets, args.repeats, seed=42 + position)
            query_record["request_schedule"] = (schedule if schedule is not None else
                                                 {"version": SCHEDULE_VERSION, "timings_skipped": True})
            payload["queries"].append(query_record)
            _event(journal, "query", query_record)
            if getattr(args, "oracle_only", False):
                status["queries_completed"] += 1
                _event(journal, "query_complete", {"dataset": row["dataset_name"], "query": position,
                                                  "queries_completed": status["queries_completed"]})
                save(Path(args.output), payload)
                continue
            for point in schedule["excluded_points"]:
                failure = {"dataset": row["dataset_name"], "query": position, **point,
                           "reason": "budget_below_one_complete_path", "phase": "eligibility",
                           "repeat": None, "schedule_version": SCHEDULE_VERSION}
                payload["method_failures"].append(failure)
                _event(journal, "failure", failure)
            disabled = set()
            points = schedule["points"]
            for ordinal, index in enumerate(schedule["warmup_order"]):
                point = points[index]
                warmup = {"dataset": row["dataset_name"], "backend": args.backend, "query": position,
                          **point, "seed": 42, "repeat": None, "phase": "warmup",
                          "point_index": index, "schedule_version": SCHEDULE_VERSION,
                          "schedule_ordinal": ordinal}
                try:
                    _request(prepared, scalar, donors, query, point, args.batch_size, 42, prediction, warmup)
                except BaseException as error:
                    disabled.add(index)
                    failure = {"dataset": row["dataset_name"], "query": position, **point,
                               "phase": "warmup", "repeat": None, "point_index": index,
                               "schedule_version": SCHEDULE_VERSION, "schedule_ordinal": ordinal,
                               "remaining_repeats_skipped": list(range(args.repeats)),
                               "reason": f"{type(error).__name__}: {error}"}
                    payload["method_failures"].append(failure)
                    _event(journal, "failure", failure)
                    if not isinstance(error, Exception):
                        raise
                finally:
                    payload.setdefault("warmups", []).append(warmup)
                    _event(journal, "warmup", warmup)
            for repeat, order in enumerate(schedule["rounds"]):
                for round_position, index in enumerate(order):
                    if index in disabled:
                        continue
                    point = points[index]
                    ordinal = len(points) + repeat * len(points) + round_position
                    receipt = {"dataset": row["dataset_name"], "backend": args.backend, "query": position,
                               **point, "repeat": repeat, "seed": 42 + repeat, "phase": "timed",
                               "point_index": index, "round_position": round_position,
                               "schedule_version": SCHEDULE_VERSION, "schedule_ordinal": ordinal}
                    try:
                        values, baseline = _request(prepared, scalar, donors, query, point,
                            args.batch_size, 42 + repeat, prediction, receipt)
                        score = metrics(values, expected, prediction, baseline) if expected is not None else {}
                        receipt.update({"audit": "exact" if n <= 10 else "full_width", "values": values.tolist(),
                                        "baseline": baseline, "prediction": prediction,
                                        "reference_converged": expected is not None,
                                        "residual": float(prediction - baseline - np.sum(values)), **score})
                        payload["records"].append(receipt)
                        _event(journal, "record", receipt)
                    except BaseException as error:
                        disabled.add(index)
                        failure = {**receipt, "status": "failed", "reason": f"{type(error).__name__}: {error}",
                                   "remaining_repeats_skipped": list(range(repeat + 1, args.repeats))}
                        payload["method_failures"].append(failure)
                        _event(journal, "failure", failure)
                        if not isinstance(error, Exception):
                            raise
            status["queries_completed"] += 1
            _event(journal, "query_complete", {"dataset": row["dataset_name"], "query": position,
                                              "queries_completed": status["queries_completed"]})
            save(Path(args.output), payload)
        failures = [r for r in payload["method_failures"] if r["dataset"] == row["dataset_name"]
                    and r["reason"] != "budget_below_one_complete_path"]
        status["status"] = "completed_with_method_failures" if failures else "completed"
    except Exception as error:
        status.update(status="failed", reason=f"{type(error).__name__}: {error}")
    if prepared is not None and endpoint_start is not None:
        status["attribution_endpoint_totals"] = {
            "requests": prepared.requests - endpoint_requests,
            "scored_rows": prepared.scored_rows - endpoint_rows,
            "elapsed_seconds": perf_counter() - endpoint_start,
            "scope": "wrapper_prediction_requests_and_rows; fit_internal_passes_excluded",
            "elapsed_scope": "post_fit_attribution_wall_time"}
    status["process_peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    status["peak_cuda_bytes"] = torch.cuda.max_memory_allocated()
    _event(journal, "dataset_close", status)
    save(Path(args.output), payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", required=True, choices=("causilo", "kumo", "tabpfn"))
    parser.add_argument("--backend-options", default="{}")
    parser.add_argument("--regression-options", default="{}",
                        help="JSON options overriding common options for regression tasks")
    parser.add_argument("--classification-options", default="{}",
                        help="JSON options overriding common options for binary/multiclass tasks")
    parser.add_argument("--oracle-only", action="store_true",
                        help="Collect oracle evidence only; intentionally skip all method warmups and timings")
    parser.add_argument("--manifest")
    parser.add_argument("--dataset", action="append")
    parser.add_argument("--queries", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--cache")
    parser.add_argument("--commit", required=True)
    parser.add_argument("--source-sha256")
    parser.add_argument("--execution-target", choices=("studio", "pool"), default="studio")
    parser.add_argument("--execution-id", help="Exact NUMS request ID for Pool")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    try:
        maps = [json.loads(value) for value in (args.backend_options,
                                               args.regression_options,
                                               args.classification_options)]
        if not all(isinstance(value, dict) for value in maps):
            raise ValueError("Options must be JSON objects")
        args.resolved_backend_options = {"regression": {**maps[0], **maps[1]},
                                         "classification": {**maps[0], **maps[2]}}
    except (ValueError, TypeError) as error:
        parser.error(f"Invalid backend options: {error}")
    args.journal_path = args.output + ".journal.jsonl"
    if Path(args.output).exists() or Path(args.journal_path).exists():
        parser.error("Output or journal exists; use a new run path to preserve previous evidence")
    if not 1 <= args.queries <= 32 or args.repeats < 1:
        parser.error("queries must be 1..32 and repeats positive")
    execution = execution_identity(args.execution_target, args.execution_id)
    source = verify_source(args.commit, args.source_sha256)
    for package, required in (("shap", "0.54.1"), ("shapiq", "1.9.0"), ("openml", "0.15.1")):
        if version(package) != required:
            raise RuntimeError(f"Expected {package}=={required}")
    rows = manifest(args.manifest)
    if args.dataset:
        if set(args.dataset) - {r["dataset_name"] for r in rows}:
            parser.error("Unknown dataset selection")
        selected = [r for r in rows if r["dataset_name"] in args.dataset]
    else:
        selected = rows
    import torch
    payload = {"config": vars(args), "commit": args.commit,
               "source": source, **execution,
               "scope": ("oracle_collection" if args.oracle_only else
                         "full_requested" if len(selected) == 51 and args.queries == 32 and args.repeats >= 20 else "pilot"),
               "acceptance": "not_assessed_oracle_collection_no_timings" if args.oracle_only else "not_assessed", "device": torch.cuda.get_device_name(),
               "python": platform.python_version(),
               "versions": {p: version(p) for p in ("numpy", "pandas", "shap", "shapiq", "openml")},
               "coverage": [{"dataset": r["dataset_name"], "task_id": int(r["task_id_str"]),
                              "backend": args.backend, "exact_audit": int(r["num_features"]) <= 10,
                              "status": "not_run" if r in selected else "not_selected", "queries_completed": 0}
                             for r in rows],
               "queries": [], "records": [], "warmups": [], "method_failures": []}
    payload["request_schedule"] = dict(SCHEDULE_POLICY)
    payload["journal_path"] = args.journal_path
    journal = EventJournal.create(args.journal_path, payload)
    save(Path(args.output), payload)
    for row in selected:
        run_dataset(row, args, payload, journal=journal)
    journal.append("run_complete", {})
    if args.oracle_only:
        print(f"Saved {len(payload['queries'])} oracle queries; 0 timed records intentional; scope=oracle_collection")
    else:
        print(f"Saved {len(payload['records'])} timed records; scope={payload['scope']}")


if __name__ == "__main__":
    main()
