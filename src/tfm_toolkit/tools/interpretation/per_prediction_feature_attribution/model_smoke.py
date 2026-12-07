"""Two-task optional-backend CUDA pilot for the existing 900-second Studio allocation.

One query per task and configurable repeats provide model/game evidence, not full
TabArena acceptance or a p95/30-percent speed claim. Saved coalition values
support CPU replay without repeating model inference.
"""

import argparse
import gc
from importlib.metadata import version
import json
import os
from pathlib import Path
import resource
import subprocess
from time import perf_counter
import traceback

import numpy as np
import pandas as pd

from tfm_toolkit import Predictor
from tfm_toolkit.backends import Causilo
from tfm_toolkit.backends.attribution import BoundScalar, _verify_causilo, prepare_attribution_backend
from . import ExactShapley, validate_batch_game
from .benchmark import metrics, run_method
from .execution import execution_identity, verify_source

SEED, BUDGET, BATCH_SIZE, REPEATS = 42, 32, 256, 5
METHODS = ("permutation", "no_reuse", "shap", "shapiq")
MODEL_OPTIONS = {"n_estimators": 1, "model_version": "1.5",
                 "use_kv_cache": True, "retain_preprocessing": True}
BACKEND_PROFILES = {
    "causilo": MODEL_OPTIONS,
    "kumo": {"size": "small", "num_estimators": 1, "regression_output": "q500"},
    "tabpfn": {"n_estimators": 1, "auto_scale_n_estimators": False,
               "fit_mode": "fit_with_cache", "inference_precision": "auto",
               "enable_torch_compile": False, "n_preprocessing_jobs": 1},
}
BACKEND_PACKAGES = {"causilo": ("causilo", "1.5.1"),
                    "kumo": ("structured-data-models", "0.3.0"),
                    "tabpfn": ("tabpfn", "10.3.0")}
TABPFN_REVISION = "06bf2ba35c80a92a3b9abb436b99cf49e7a0365e"
TABPFN_FILENAME = "tabpfn-v3.5-20260909.safetensors"


def _backend_options(backend, raw):
    supplied = json.loads(raw)
    if not isinstance(supplied, dict):
        raise ValueError("backend-options must be a JSON object")
    if set(supplied) & {"task", "device", "seed", "native_batch_rows"}:
        raise ValueError("task/device/seed/native_batch_rows use the explicit pilot controls")
    options = {**BACKEND_PROFILES[backend], **supplied}
    if backend in ("causilo", "tabpfn") and options.get("random_state", SEED) != SEED:
        raise ValueError("random_state must match the pilot seed")
    if backend == "causilo" and options.get("model_version") != "1.5":
        raise ValueError("Causilo pilot requires model_version='1.5'")
    return options


def _tabpfn_options(options):
    """Resolve only the approved default; call after CUDA/receipt/version checks."""
    options = dict(options)
    options.setdefault("checkpoint_revision", TABPFN_REVISION)
    if options.get("model_path") is None:
        if options["checkpoint_revision"] != TABPFN_REVISION:
            raise ValueError("Automatic TabPFN download requires the approved base revision.")
        from huggingface_hub import hf_hub_download
        options["model_path"] = hf_hub_download(
            repo_id="Prior-Labs/tabpfn_3_5", filename=TABPFN_FILENAME,
            revision=TABPFN_REVISION)
    return options


def fixtures():
    """Fixed original-column inputs with a categorical classification player."""
    rng = np.random.default_rng(SEED)
    regression = pd.DataFrame(rng.normal(size=(64, 3)), columns=["a", "b", "c"])
    classification = pd.DataFrame({"a": rng.normal(size=64), "b": rng.normal(size=64),
                                   "category": pd.Categorical(
                                       np.where(np.arange(64) % 2, "high", "low"),
                                       categories=["low", "high"])})
    regression_y = regression.a * 2 + regression.b * regression.c
    classification_y = pd.Series(np.where(
        classification.a + .5 * classification.b + (classification.category == "high") > .5,
        "positive", "negative"), index=classification.index)
    return [("regression", regression, regression_y,
             pd.DataFrame([[.4, -.2, .8]], columns=regression.columns)),
            ("classification", classification, classification_y,
             pd.DataFrame({"a": [.4], "b": [-.2], "category": pd.Categorical(
                 ["high"], categories=classification.category.cat.categories)}))]


class _SharedRegression:
    """Count shared Predictor calls without changing its public implementation."""
    def __init__(self, predictor, provenance):
        self.predictor, self.provenance = predictor, provenance
        self.requests = self.scored_rows = 0

    def predict(self, queries):
        self.requests += 1
        self.scored_rows += len(queries)
        return self.predictor.predict(queries)

    def scalar_for(self, query):
        return BoundScalar(self.predict)


def _request(prepared, background, query, original_scalar, method, seed, *,
             expected_prediction=None, batch_size=BATCH_SIZE, budget=BUDGET):
    initial_requests, initial_rows = prepared.requests, prepared.scored_rows
    start = perf_counter()
    scalar = prepared.scalar_for(query)
    if (scalar.class_index != original_scalar.class_index
            or scalar.class_label != original_scalar.class_label):
        raise ValueError("Class binding changed between warm requests.")
    binding_ms = (perf_counter() - start) * 1000
    binding_requests = prepared.requests - initial_requests
    binding_rows = prepared.scored_rows - initial_rows
    values, baseline, requests, rows, elapsed = run_method(
        scalar, background, query, method, budget, batch_size, seed,
        expected_prediction=expected_prediction)
    total_ms = (perf_counter() - start) * 1000
    values = np.asarray(values, dtype=float)
    if values.shape != (len(query.columns),) or not np.isfinite(values).all() or not np.isfinite(baseline):
        raise ValueError("Warm request returned invalid attribution values/baseline.")
    return {"method": method, "budget": budget, "seed": seed, "values": values.tolist(),
            "baseline": float(baseline), "requests": prepared.requests - initial_requests,
            "scored_rows": prepared.scored_rows - initial_rows,
            "game_requests": requests, "game_scored_rows": rows,
            "binding_requests": binding_requests, "binding_scored_rows": binding_rows,
            "binding_ms": binding_ms, "attribution_ms": elapsed * 1000, "elapsed_ms": total_ms}


def audit_case(prepared, background, query, case, output, checkpoint=lambda: None, *,
               batch_size=BATCH_SIZE, budget=BUDGET, repeats=REPEATS):
    """Exercise actual game contracts; run_method imports optional baselines lazily."""
    dataset = case["dataset"]
    case["stage"] = "original_prediction_and_mixed_mask_contract"
    initial_requests, initial_rows = prepared.requests, prepared.scored_rows
    start = perf_counter()
    scalar = prepared.scalar_for(query)
    prediction = float(scalar(query).iloc[0])
    binding_seconds = perf_counter() - start
    initial_cost = {"requests": prepared.requests - initial_requests,
                    "scored_rows": prepared.scored_rows - initial_rows}
    if not np.isfinite(prediction):
        raise ValueError("Original prediction must be finite.")
    parity_requests, parity_rows = prepared.requests, prepared.scored_rows
    parity = validate_batch_game(scalar, background, query,
                                 samples=16, batch_size=batch_size, seed=SEED)
    parity.update(native_requests=prepared.requests - parity_requests,
                  native_scored_rows=prepared.scored_rows - parity_rows)
    case["game_parity"] = parity
    if not parity["passed"]:
        raise ValueError(f"Mixed-mask batching changes the game: {parity['max_absolute_error']}")
    case["stage"] = "exact_enumeration"
    start = perf_counter()
    oracle_requests, oracle_rows = prepared.requests, prepared.scored_rows
    exact = ExactShapley(scalar, background, batch_size=batch_size).explain(query, expected_prediction=prediction)
    if not np.isclose(exact.prediction, prediction, rtol=1e-5, atol=1e-6):
        raise ValueError("Full-coalition game differs from the original prediction.")
    if not np.isclose(exact.residual, 0., rtol=0., atol=1e-6 + 1e-5 * abs(prediction)):
        raise ValueError("Exact Shapley reconstruction residual exceeds numerical tolerance.")
    output["queries"].append({"dataset": dataset, "backend": case.get("backend", "causilo"),
        "query": 0, "task": case["task"],
        "class_index": scalar.class_index, "class_label": scalar.class_label,
        "prediction": prediction, "binding_seconds": binding_seconds,
        "initial_prediction_cost": initial_cost,
        "baseline": exact.baseline, "oracle_values": exact.values.tolist(),
        "coalition_values": list(exact.coalition_values), "reference_converged": True,
        "game_parity": parity, "residual": exact.residual,
        "oracle_cost": {"requests": prepared.requests - oracle_requests,
                        "scored_rows": prepared.scored_rows - oracle_rows,
                        "game_requests": exact.requests, "game_scored_rows": exact.scored_rows,
                        "elapsed_seconds": perf_counter() - start}})
    checkpoint()
    case["stage"] = "warm_methods"
    for method in METHODS:
        try:
            warmup = _request(prepared, background, query, scalar, method, SEED,
                              expected_prediction=prediction, batch_size=batch_size, budget=budget)
            case.setdefault("warmup_costs", []).append({k: warmup[k] for k in
                ("method", "requests", "scored_rows", "elapsed_ms")})
            for repeat in range(repeats):
                record = _request(prepared, background, query, scalar, method, SEED + repeat,
                                  expected_prediction=prediction, batch_size=batch_size, budget=budget)
                record.update(dataset=dataset, backend=case.get("backend", "causilo"), task=case["task"],
                              query=0, repeat=repeat, audit="exact", prediction=prediction,
                              class_index=scalar.class_index, class_label=scalar.class_label,
                              **metrics(record["values"], exact.values, prediction, record["baseline"]))
                output["records"].append(record)
        except Exception as error:
            output["method_failures"].append({"dataset": dataset, "method": method,
                "budget": budget, "reason": f"{type(error).__name__}: {error}",
                "traceback": traceback.format_exc()})
        checkpoint()
    case["status"] = ("completed_with_method_failures" if any(
        failure["dataset"] == dataset for failure in output["method_failures"]) else "completed")
    case["native_requests_total"] = prepared.requests
    case["native_scored_rows_total"] = prepared.scored_rows
    case["stage"] = "finished"


def _save(path, payload):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False, default=str) + "\n")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--backend", choices=tuple(BACKEND_PROFILES), default="causilo")
    parser.add_argument("--backend-options", default="{}", help="JSON overriding the selected smoke profile")
    parser.add_argument("--budget", type=int, default=BUDGET)
    parser.add_argument("--repeats", type=int, default=REPEATS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE,
                        help="Maximum requested rows per game call; use 1 for initial singleton audits")
    parser.add_argument("--commit")
    parser.add_argument("--source-sha256")
    parser.add_argument("--execution-id")
    parser.add_argument("--native-batch-rows", type=int,
                        help="Explicit fixed-shape padded execution mode, including original class/prediction binding")
    args = parser.parse_args()
    try:
        options = _backend_options(args.backend, args.backend_options)
    except (ValueError, TypeError) as error:
        parser.error(str(error))
    if args.budget < 1 or args.repeats < 1:
        parser.error("budget and repeats must be positive")
    if args.batch_size < 1:
        parser.error("batch-size must be positive")
    if args.native_batch_rows is not None and args.native_batch_rows < 1:
        parser.error("native-batch-rows must be positive")
    path = Path(args.output)
    if path.exists():
        parser.error("Output exists; choose a new pilot path.")
    path.parent.mkdir(parents=True, exist_ok=True)
    output = {"scope": f"{args.backend} two-task synthetic pilot: one query and {args.repeats} repeats per task at budget {args.budget}",
              "backend": args.backend,
              "acceptance": "not_assessed_no_full_scope_or_30_percent_claim", "seed": SEED,
              "budget": args.budget, "repeats": args.repeats, "batch_size": args.batch_size,
              "config": vars(args), "cases": [], "queries": [], "records": [], "method_failures": []}
    try:
        output["phase"] = "source_verification"
        commit = args.commit or subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        output["source"] = verify_source(commit, args.source_sha256)
        output["commit"] = output["source"]["commit"]
        output["phase"] = "cuda_probe"
        import torch
        probe = {"cuda_available": torch.cuda.is_available(), "cuda_device_count": torch.cuda.device_count(),
                 "torch_version": torch.__version__, "torch_cuda_version": torch.version.cuda,
                 "slurm_identity_present": bool(os.environ.get("SLURM_JOB_ID")),
                 "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}
        output["runtime_probe"] = probe
        print(json.dumps({"runtime_probe": probe}), flush=True)
        _save(path, output)
        output["phase"] = "allocation_receipt"
        output.update(execution_identity("studio", args.execution_id))
        if not probe["cuda_available"] or probe["cuda_device_count"] != 1:
            raise RuntimeError("Pilot requires exactly one accessible allocated CUDA device.")
        output["device"] = torch.cuda.get_device_name(0)
        output["phase"] = "dependency_contract"
        backend_package, backend_version = BACKEND_PACKAGES[args.backend]
        output["versions"] = {p: version(p) for p in (backend_package, "torch", "numpy", "pandas", "shap", "shapiq")}
        for package, expected in ((backend_package, backend_version), ("shap", "0.54.1"), ("shapiq", "1.9.0")):
            if output["versions"][package] != expected:
                raise RuntimeError(f"Pilot requires {package}=={expected}.")
        if args.backend == "tabpfn":
            output["phase"] = "checkpoint_resolution"
            start = perf_counter()
            options = _tabpfn_options(options)
            output["checkpoint_resolution_seconds"] = perf_counter() - start
        output["resolved_backend_options"] = options
        for task, context, labels, query in fixtures():
            output["phase"] = f"{task}_case"
            case = {"dataset": f"{args.backend}_synthetic_{task}", "backend": args.backend,
                    "task": task, "status": "started",
                    "stage": "model_setup", "context_rows": 64, "background_rows": 32,
                    "original_columns": list(context.columns),
                    "original_dtypes": [str(t) for t in context.dtypes],
                    "donor_indices": list(range(32)), "query_rows": 1}
            output["cases"].append(case)
            torch.cuda.reset_peak_memory_stats()
            _save(path, output)
            prepared = predictor = None
            try:
                start = perf_counter()
                if args.backend == "causilo" and task == "regression" and args.native_batch_rows is None:
                    sdk_options = dict(options)
                    checkpoint_revision = sdk_options.pop("checkpoint_revision", None)
                    sdk_options.setdefault("random_state", SEED)
                    backend = Causilo(task, device="cuda", **sdk_options)
                    predictor = Predictor(backend=backend).fit(context, labels)
                    checkpoint = _verify_causilo(task, sdk_options.get("checkpoint_path"),
                        **({"revision": checkpoint_revision} if checkpoint_revision is not None else {}))
                    provenance = {"backend": "causilo", "package_version": version("causilo"),
                                  "task": task, "device": "cuda", "seed": SEED,
                                  "effective_options": {"device": "cuda", **sdk_options},
                                  "route": "shared Predictor/Causilo.prepare", **checkpoint}
                    prepared = _SharedRegression(predictor, provenance)
                else:
                    prepared = prepare_attribution_backend(args.backend, task, context, labels,
                        device="cuda", seed=SEED, native_batch_rows=args.native_batch_rows, **options)
                case["model_setup_seconds"] = perf_counter() - start
                case["model"] = prepared.provenance
                audit_case(prepared, context.iloc[:32], query, case, output,
                           checkpoint=lambda: _save(path, output), batch_size=args.batch_size,
                           budget=args.budget, repeats=args.repeats)
            except Exception as error:
                case.update(status="failed", reason=f"{type(error).__name__}: {error}",
                            traceback=traceback.format_exc())
            case["peak_cuda_bytes"] = torch.cuda.max_memory_allocated()
            case["process_peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            _save(path, output)
            prepared = predictor = None
            gc.collect()
            torch.cuda.empty_cache()
        output["phase"] = "case_summary"
        output["status"] = "completed" if all(c["status"] == "completed" for c in output["cases"]) else "failed"
        _save(path, output)
        if output["status"] != "completed":
            raise RuntimeError("Pilot contains failed cases or baseline requests; inspect saved diagnostics.")
        print(f"Saved two-task pilot: {len(output['queries'])} exact games, {len(output['records'])} timed requests.")
    except Exception as error:
        output.setdefault("status", "setup_failed")
        output["failure"] = {"phase": output.get("phase"),
                             "reason": f"{type(error).__name__}: {error}", "traceback": traceback.format_exc()}
        _save(path, output)
        raise


if __name__ == "__main__":
    main()
