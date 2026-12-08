"""Reproducible regression/classification pilot; not the Core2K gate.

Use --bundle for an approved held-out split directory containing train.csv,
test.csv and metadata.json. Each CSV contains a target column. Metadata must
name dataset, revision, split_id, partition, and license. No split is generated
from a supplied bundle. --smoke uses independently generated data only.
"""

import argparse
import gc
import hashlib
import json
import os
import platform
import re
import subprocess
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from tfm_toolkit import Predictor
from tfm_toolkit.backends import Causilo, Kumo, TabPFN
from . import BankPredictor, ContextBank, PreparedBackendCache, FixedContext, HybridContext, LeafContext, MixedFeatureContext, NearestContext, ProbabilityPredictor
from .example import ContextMean
from .metrics import score_predictions
from .inner_validation import choose_baseline, validate_folds
from .tuning import tune_mixed_weights, tune_fusion_weights
from .leaf_tuning import tune_leaf_parameters


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def code_provenance(args):
    package = Path(__file__).resolve().parents[3]
    repository = package.parent.parent
    declared = getattr(args, "code_revision", None)
    if (repository / ".git").exists():
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repository, text=True).strip()
        if declared is not None and declared != commit:
            raise ValueError("Declared code revision differs from this checkout.")
        status = subprocess.check_output(["git", "status", "--porcelain"], cwd=repository, text=True).splitlines()
        diff_hash = hashlib.sha256(subprocess.check_output(["git", "diff", "HEAD"], cwd=repository)).hexdigest()
    else:
        if declared is None or not re.fullmatch(r"[0-9a-f]{40}", declared):
            raise ValueError("Packed source/wheel requires --code-revision with the frozen 40-character commit.")
        commit, status, diff_hash = declared, None, None
    files = {str(path.relative_to(package)): digest(path) for path in sorted(package.rglob("*.py"))}
    return {"git_commit": commit, "git_dirty": bool(status) if status is not None else None,
            "git_status": status, "tracked_diff_sha256": diff_hash,
            "package_source_sha256": hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()}


def load_split(args):
    if args.smoke:
        rng = np.random.default_rng(args.seed)
        def table(n):
            x = rng.uniform(-2, 2, (n, 3))
            return pd.DataFrame({"x0": x[:, 0], "x1": x[:, 1], "x2": x[:, 2],
                                 "target": x[:, 0] ** 2 + x[:, 1] + .05 * rng.normal(size=n)})
        task = args.task or "regression"
        train, test = table(args.pool_rows), table(args.queries)
        if task != "regression":
            for frame in (train, test):
                frame["target"] = np.digitize(frame.target, [1.5] if task == "binary" else [0., 2.])
        return train, test, {
            "dataset": f"generated-local-{task}", "revision": "generator-v1",
            "split_id": f"seed-{args.seed}", "partition": "independent-generated",
            "task_type": task, "classes": None if task == "regression" else list(range(2 if task == "binary" else 3)),
            "license": "repository-generated", "official_gate_eligible": False}
    root = Path(args.bundle)
    metadata = json.loads((root / "metadata.json").read_text())
    for field in ("dataset", "revision", "split_id", "partition", "license"):
        if not metadata.get(field):
            raise ValueError(f"Split metadata lacks {field}.")
    metadata["file_sha256"] = {p: digest(root / p) for p in ("train.csv", "test.csv", "metadata.json")}
    metadata["official_gate_eligible"] = False  # Requires manifest verification by full-suite runner.
    frames = [pd.read_csv(root / name, float_precision="round_trip") for name in ("train.csv", "test.csv")]
    if "train_positions" in metadata or "test_positions" in metadata:
        for i, name in enumerate(("train", "test")):
            positions = metadata.get(f"{name}_positions")
            if (not isinstance(positions, list) or len(positions) != len(frames[i])
                    or any(isinstance(row, bool) or not isinstance(row, int) or row < 0 for row in positions)
                    or len(set(positions)) != len(positions)):
                raise ValueError("Declared source row IDs must be complete unique nonnegative integers.")
            ordered_hash = hashlib.sha256(np.asarray(positions, dtype="<i8").tobytes()).hexdigest()
            if ordered_hash != metadata.get(f"{name}_row_sha256"):
                raise ValueError("Declared source row IDs differ from their ordered hash.")
            frames[i].index = pd.Index(positions, name="source_row_id")
        if set(metadata["train_positions"]) & set(metadata["test_positions"]):
            raise ValueError("Declared source train/test row IDs overlap.")
    if metadata.get("feature_schema"):
        from .feature_io import decode_features
        for i, frame in enumerate(frames):
            labels = frame.pop(args.target)
            frames[i] = decode_features(frame, metadata["feature_schema"], training=i == 0)
            frames[i][args.target] = labels
    return *frames, metadata


def synchronize(device):
    if device.startswith("cuda"):
        import torch
        torch.cuda.synchronize(torch.device(device))


def make_backend(args, classification):
    task = "classification" if classification else "regression"
    expected = getattr(args, "checkpoint_sha256", None)
    if args.backend in ("kumo", "tabpfn") and (not args.checkpoint or not expected):
        raise ValueError("Kumo/TabPFN require an explicit approved checkpoint and --checkpoint-sha256.")
    if expected is not None:
        if not args.checkpoint or digest(Path(args.checkpoint)) != expected:
            raise ValueError("Checkpoint does not match the declared SHA256.")
    if args.backend == "demo":
        return ContextMean()
    if args.backend == "causilo":
        return Causilo(task, device=args.device, model_version="1.5", mode=args.model_mode,
                       random_state=args.seed, use_kv_cache=True, checkpoint_path=args.checkpoint,
                       reuse_model=args.reuse_model)
    if args.backend == "kumo":
        return Kumo(task, checkpoint_path=args.checkpoint, device=args.device, seed=args.seed,
                    size=args.kumo_size, num_estimators=8, estimator_batch_size=1,
                    regression_summary=args.regression_summary, reuse_model=args.reuse_model)
    if args.backend == "tabpfn":
        return TabPFN(task, checkpoint_path=args.checkpoint, checkpoint_sha256=expected,
                      device=args.device, random_state=args.seed, n_estimators=8,
                      fit_mode=args.tabpfn_fit_mode, reuse_model=args.reuse_model)
    raise ValueError("Unknown backend.")


def make_native_fixed_backend(args, classification):
    """Causilo's own cached per-member cap, in addition to stratified fixed rows."""
    if args.backend != "causilo":
        raise ValueError("The SDK-native capped control is Causilo-specific.")
    provider = make_backend(args, classification)
    provider.model_options["max_context"] = args.k
    return provider


def run(args, *, backend_override=None, backend_factory_override=None):
    amortized_requests = getattr(args, "amortized_requests", 0)
    if amortized_requests not in (0, 1000):
        raise ValueError("Use zero (disabled) or exactly 1000 actual amortization requests.")
    amortized_rows = []
    code = code_provenance(args)
    train, test, metadata = load_split(args)
    limit = getattr(args, "preflight_query_limit", None)
    if limit is not None:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 30:
            raise ValueError("Preflight query limit must be at least 30.")
        full_rows = len(test)
        test = test.iloc[:limit].copy()
        metadata["query_evaluation"] = {"full_test_rows": full_rows, "evaluated_rows": len(test),
            "complete_outer_partition": len(test) == full_rows,
            "purpose": "explicit preflight subset, never an official complete-split measurement"}
    task = metadata.get("task_type", "regression")
    if task not in ("regression", "binary", "multiclass") or (args.task is not None and args.task != task):
        raise ValueError("Task argument must match the declared split task type.")
    classification = task != "regression"
    classes = metadata.get("classes") if classification else None
    y_train, y_test = train.pop(args.target), test.pop(args.target)
    if len(test) < 1 or len(train) < 2:
        raise ValueError("At least one held-out query and two training rows are required.")
    if classification and (not isinstance(classes, list) or len(classes) < 2):
        raise ValueError("Classification bundles must declare at least two class codes.")
    if not np.isfinite(y_train).all() or not np.isfinite(y_test).all():
        raise ValueError("Pilot labels must be finite numeric values (classification uses declared class codes).")
    if classification and args.backend == "demo":
        raise ValueError("The label-mean demo is regression-only; use a real classification provider.")
    source_ties = "train_positions" in metadata
    geometry_options = {"embedding_columns": getattr(args, "embedding_columns", ()),
                        "tie_by_index": source_ties}
    leaf_options = {"n_neighbors": args.k, "classification": classification, "seed": args.seed,
                    "thread_count": 1, "tie_by_index": source_ties}
    backend = backend_override if backend_override is not None else make_backend(args, classification)
    policies = {"global": None, "fixed": FixedContext(args.k, seed=args.seed, classification=classification),
                "numeric": NearestContext(min(args.k, len(train)), classification=classification),
                "mixed": MixedFeatureContext(args.k, classification=classification,
                    **geometry_options)}
    if getattr(args, "skip_numeric", False):
        del policies["numeric"]
    if args.include_leaf:
        policies["leaf"] = LeafContext(**leaf_options)
    if getattr(args, "include_hybrid", False):
        policies["hybrid"] = HybridContext(args.k, classification=classification, seed=args.seed,
            fusion_weight=args.fusion_weight, thread_count=1,
            **geometry_options)
    if getattr(args, "include_bank", False):
        policies["bank"] = ContextBank(HybridContext(args.k, classification=classification,
            seed=args.seed, fusion_weight=args.fusion_weight, thread_count=1,
            **geometry_options),
            bank_size=args.bank_size, seed=args.seed,
            global_fraction=getattr(args, "bank_global_fraction", 0.0))
    if args.backend == "causilo":
        policies["native_fixed"] = None
    candidate_arm = getattr(args, "candidate_arm", "mixed")
    if candidate_arm not in policies:
        raise ValueError("Requested candidate arm is not enabled.")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    records, predictions = {}, []
    latency_requests = []

    def complete_latency_samples(name, latencies, predict_query, *, device=None):
        # Small official folds retain one quality prediction per row. Additional
        # cyclic timing requests contribute only to latency, never quality weight.
        for request, latency in enumerate(latencies):
            latency_requests.append({"arm": name, "request_position": request,
                "query_position": request, "latency_ms": latency})
        active_device = args.device if device is None else device
        for request in range(len(latencies), 30):
            position = request % len(test)
            synchronize(active_device)
            started = perf_counter()
            predict_query(test.iloc[position:position + 1])
            synchronize(active_device)
            latency = (perf_counter() - started) * 1000
            latencies.append(latency)
            latency_requests.append({"arm": name, "request_position": request,
                "query_position": position, "latency_ms": latency})
        pd.DataFrame(latency_requests).to_csv(output / "latency-requests.csv", index=False)
    retrieval_checks = {}
    def independent_backend():
        if backend_override is not None:
            if backend_factory_override is None:
                raise ValueError("Resident fixture requires an independent backend factory.")
            return backend_factory_override()
        options = argparse.Namespace(**{**vars(args), "reuse_model": False})
        return make_backend(options, classification)

    def make_predictor(policy=None):
        # The pilot has no per-query eligibility restrictions. If every source
        # row fits, use the resident full-context path for every arm.
        if args.k >= len(train):
            policy = None
        if isinstance(policy, ContextBank):
            return BankPredictor(backend_factory=independent_backend, context_policy=policy, classes=classes)
        # Fixed source sampling must retain its prepared model on inner queries,
        # just as the explicit fixed arm does during outer evaluation.
        active_backend = (PreparedBackendCache(independent_backend, max_contexts=1)
            if isinstance(policy, FixedContext) and policy.eligibility is None else backend)
        if classification:
            return ProbabilityPredictor(backend=active_backend, classes=classes, context_policy=policy)
        return Predictor(backend=active_backend, context_policy=policy)

    def make_native_predictor():
        native = make_native_fixed_backend(args, classification)
        return (ProbabilityPredictor(backend=native, classes=classes) if classification
                else Predictor(backend=native))

    def predict(predictor, queries):
        return predictor.predict_proba(queries) if classification else predictor.predict(queries)

    def as_prediction(values):
        return (pd.DataFrame(values, index=y_test.index, columns=classes) if classification
                else pd.Series(values, index=y_test.index))

    def measurements(values):
        scores = score_predictions(y_test, as_prediction(values), task=task, classes=classes)
        if not classification:
            scores["rmse"] = scores["error"]
        return scores

    def request_record(name, i, value, latency):
        return {"arm": name, "query_position": i, "target": float(y_test.iloc[i]),
                "prediction": json.dumps(value) if classification else float(value),
                "latency_ms": latency, "task_type": task,
                "probability_normalization": "float64_rows" if classification else "none",
                "classes": json.dumps(classes) if classification else ""}

    baseline_selection, tuning = None, {}
    tune = getattr(args, "tune_selectors", False)
    if tune and not getattr(args, "select_baseline", False):
        raise ValueError("Selector tuning requires --select-baseline and source-derived inner folds.")
    if getattr(args, "select_baseline", False):
        if not args.include_leaf:
            raise ValueError("Inner baseline selection requires --include-leaf for the full baseline set.")
        plan = metadata.get("inner_validation")
        if not plan or plan.get("generator") != "DataFoundry.BenchmarkTask.validation_split":
            raise ValueError("Inner baseline selection requires a source-derived Data Foundry plan.")
        folds = [(f["train"], f["validation"]) for f in plan["folds"]]
        boundaries = plan.get("boundary_groups", {})
        for boundary in boundaries.values():
            validate_folds(len(train), folds, groups=boundary)
        mixed_options = {"n_neighbors": args.k, "classification": classification, **geometry_options}
        if tune:
            inner_options = dict(folds=folds,
                score=lambda expected, prediction: score_predictions(expected, prediction, task=task, classes=classes)["error"],
                regime=plan["regime"], groups=next(iter(boundaries.values()), None), times=plan.get("times"),
                prediction_method="predict_proba" if classification else "predict")
            tuning["mixed"] = tune_mixed_weights(train, y_train, n_neighbors=args.k,
                classification=classification, predictor_factory=make_predictor,
                policy_options=geometry_options, **inner_options)
            mixed_options = tuning["mixed"]["selected_configuration"]
            policies["mixed"] = MixedFeatureContext(**mixed_options)
            tuning["leaf"] = tune_leaf_parameters(train, y_train, n_neighbors=args.k,
                classification=classification, predictor_factory=make_predictor,
                policy_options={"seed": args.seed, "thread_count": 1, "tie_by_index": source_ties}, **inner_options)
            leaf_options = tuning["leaf"]["selected_configuration"]
            policies["leaf"] = LeafContext(**leaf_options)
            learned_options = {key: leaf_options[key] for key in ("seed", "thread_count", "iterations", "depth")}
            if getattr(args, "include_hybrid", False):
                modality_options = {k: mixed_options[k] for k in
                    ("numeric_weight", "categorical_weight", "text_weight", "embedding_columns", "tie_by_index")}
                tuning["hybrid"] = tune_fusion_weights(train, y_train, n_neighbors=args.k,
                    classification=classification, predictor_factory=make_predictor,
                    policy_options={**modality_options, **learned_options}, **inner_options)
                policies["hybrid"] = HybridContext(**tuning["hybrid"]["selected_configuration"])
            if getattr(args, "include_bank", False):
                modality_options = {k: mixed_options[k] for k in
                    ("numeric_weight", "categorical_weight", "text_weight", "embedding_columns", "tie_by_index")}
                tuning["bank"] = tune_fusion_weights(train, y_train, n_neighbors=args.k,
                    classification=classification,
                    predictor_factory=lambda base: make_predictor(ContextBank(base, bank_size=args.bank_size, seed=args.seed,
                        global_fraction=getattr(args, "bank_global_fraction", 0.0))),
                    policy_options={**modality_options, **learned_options}, **inner_options)
                tuning["bank"]["bank_size"] = args.bank_size
                tuning["bank"]["global_fraction"] = getattr(args, "bank_global_fraction", 0.0)
                policies["bank"] = ContextBank(HybridContext(**tuning["bank"]["selected_configuration"]),
                    bank_size=args.bank_size, seed=args.seed,
                    global_fraction=getattr(args, "bank_global_fraction", 0.0))
            (output / "inner-tuning.json").write_text(json.dumps(tuning, indent=2) + "\n")
        candidates = {
            "fixed": lambda: make_predictor(FixedContext(args.k, seed=args.seed, classification=classification)),
            "mixed": lambda: make_predictor(MixedFeatureContext(**mixed_options)),
            "leaf": lambda: make_predictor(LeafContext(**leaf_options)),
        }
        if args.backend == "causilo":
            candidates["native_fixed"] = make_native_predictor
        baseline_selection = choose_baseline(train, y_train, candidates=candidates, folds=folds,
            score=lambda expected, prediction: score_predictions(expected, prediction, task=task, classes=classes)["error"],
            regime=plan["regime"], groups=next(iter(boundaries.values()), None), times=plan.get("times"),
            prediction_method="predict_proba" if classification else "predict", query_batch_size=1)
        (output / "inner-selection.json").write_text(json.dumps(baseline_selection, indent=2) + "\n")

    batch_rng = np.random.default_rng(args.seed)
    batch_positions = [batch_rng.choice(len(test), size=32, replace=len(test) < 32)
                       for _ in range(getattr(args, "batch32_batches", 10))]
    predictor = None
    for name, policy in policies.items():
        predictor = None
        if backend_override is None:
            backend = None
        gc.collect()
        synchronize(args.device)
        if args.device.startswith("cuda"):
            import torch
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(torch.device(args.device))
        start = perf_counter()
        if backend_override is None:
            backend = make_backend(args, classification)
        if name == "native_fixed":
            predictor = make_native_predictor().fit(train, y_train)
            retrieval_checks[name] = {"peer_and_order_independent": True,
                "basis": "SDK static class-aware sampling during one fit; no per-query selection",
                "max_context_per_member": args.k}
        elif name == "fixed":
            rows = list(next(policy.prepare(train, y_train)(test.iloc[:1])))
            predictor = make_predictor().fit(train.iloc[rows], y_train.iloc[rows])
        else:
            predictor = make_predictor(policy).fit(train, y_train)
        synchronize(args.device)
        setup_ms = (perf_counter() - start) * 1000
        if policy is not None:
            select = policy.prepare(train, y_train)
            selected = list(select(test))
            independent = [next(select(test.iloc[i:i + 1])) for i in range(len(test))]
            invariant = selected == independent and selected[::-1] == list(select(test.iloc[::-1]))
            if not invariant:
                raise ValueError(f"{name} retrieval changed with query peers or order.")
            retrieval_checks[name] = {"peer_and_order_independent": True,
                "selected_positions_sha256": hashlib.sha256(json.dumps(selected).encode()).hexdigest()}
        warmup_start = perf_counter()
        predict(predictor, test.iloc[:1])
        synchronize(args.device)
        warmup_ms = (perf_counter() - warmup_start) * 1000
        latencies, values = [], []
        for i in range(len(test)):
            synchronize(args.device)
            start = perf_counter()
            result = predict(predictor, test.iloc[i:i + 1])
            synchronize(args.device)
            latencies.append((perf_counter() - start) * 1000)
            value = result.iloc[0].tolist() if classification else float(result.iloc[0])
            if not np.isfinite(value).all():
                raise ValueError(f"{name} returned nonfinite prediction at query {i}.")
            values.append(value)
            predictions.append(request_record(name, i, value, latencies[-1]))
        complete_latency_samples(name, latencies, lambda queries: predict(predictor, queries))
        batch_times = []
        for positions in batch_positions:
            synchronize(args.device)
            start = perf_counter()
            batch = predict(predictor, test.iloc[positions])
            synchronize(args.device)
            batch_times.append((perf_counter() - start) * 1000)
            # Prediction differences may be model-dependent; record rather than hide.
            if not np.allclose(batch.to_numpy(float), np.asarray(values)[positions], rtol=1e-5, atol=1e-7):
                records.setdefault("batch_prediction_difference", []).append(name)
        records[name] = {**measurements(values),
                         "setup_ms": setup_ms, "p95_single_query_ms": float(np.quantile(latencies, .95)),
                         "warmup_ms": warmup_ms,
                         "peak_allocated_bytes": torch.cuda.max_memory_allocated(torch.device(args.device)) if args.device.startswith("cuda") else None,
                         "batch32_ms": batch_times, "requests": len(test), "timing_requests": len(latencies),
                         "context_rows": len(train) if name == "global" else min(args.k, len(train)),
                         "backend_input_rows": len(train) if policy is None else min(args.k, len(train)),
                         "context_rows_semantics": "SDK per-member cap" if name == "native_fixed" else "rows passed to each prepared context",
                         "resident_contexts": predictor.cache_count if isinstance(predictor, BankPredictor) else 1 if policy is None or name == "fixed" or args.k >= len(train) else 0}
        if amortized_requests:
            # Separate actual requests; repeating small held-out folds changes no
            # quality weighting and is explicit in the saved timing artifact.
            synchronize(args.device)
            amortized_start = perf_counter()
            for request in range(amortized_requests):
                query = request % len(test)
                synchronize(args.device)
                start = perf_counter()
                predict(predictor, test.iloc[query:query + 1])
                synchronize(args.device)
                amortized_rows.append({"arm": name, "request_position": request,
                    "query_position": query, "latency_ms": (perf_counter() - start) * 1000})
            wall_ms = (perf_counter() - amortized_start) * 1000
            records[name]["actual_amortization"] = {"requests": amortized_requests,
                "query_order": "cyclic official test order; no additional quality weight",
                "wall_ms": wall_ms, "setup_plus_warmup_plus_requests_ms": setup_ms + warmup_ms + wall_ms,
                "amortized_ms_per_request": (setup_ms + warmup_ms + wall_ms) / amortized_requests}
            pd.DataFrame(amortized_rows).to_csv(output / "amortization-requests.csv", index=False)
        pd.DataFrame(predictions).to_csv(output / "predictions.csv", index=False)
    # CPU matched-neighbor control includes retrieval, assembly and reduction.
    start = perf_counter()
    selector = policies["mixed"].prepare(train, y_train)
    knn_setup_ms = (perf_counter() - start) * 1000

    def knn(queries):
        values = []
        for rows in selector(queries):
            labels = y_train.iloc[list(rows)]
            values.append([float((labels == c).mean()) for c in classes] if classification
                          else float(labels.mean()))
        return values

    start = perf_counter()
    knn(test.iloc[:1])
    knn_warmup_ms = (perf_counter() - start) * 1000
    matched, knn_latencies, knn_batches = [], [], []
    for i in range(len(test)):
        start = perf_counter()
        value = knn(test.iloc[i:i + 1])[0]
        knn_latencies.append((perf_counter() - start) * 1000)
        matched.append(value)
        predictions.append(request_record("matched_neighbor_knn", i, value, knn_latencies[-1]))
    complete_latency_samples("matched_neighbor_knn", knn_latencies, knn, device="cpu")
    for positions in batch_positions:
        start = perf_counter()
        knn(test.iloc[positions])
        knn_batches.append((perf_counter() - start) * 1000)
    records["matched_neighbor_knn"] = {**measurements(matched), "setup_ms": knn_setup_ms,
        "warmup_ms": knn_warmup_ms, "p95_single_query_ms": float(np.quantile(knn_latencies, .95)),
        "batch32_ms": knn_batches, "requests": len(test), "timing_requests": len(knn_latencies), "context_rows": min(args.k, len(train)),
        "execution_device": "cpu", "peak_allocated_bytes": None}
    pd.DataFrame(predictions).to_csv(output / "predictions.csv", index=False)
    versions = {p: version(p) for p in ("numpy", "pandas")}
    try:
        versions["tfm-toolkit"] = version("tfm-toolkit")
    except PackageNotFoundError:
        versions["tfm-toolkit"] = "source checkout; see git_commit and package_source_sha256"
    device = {"requested": args.device}
    packages = {"causilo": "causilo", "kumo": "structured-data-models", "tabpfn": "tabpfn"}
    if args.backend in packages:
        import torch
        versions.update({p: version(p) for p in (packages[args.backend], "torch", "scikit-learn")})
        device.update({"name": torch.cuda.get_device_name(torch.device(args.device)) if args.device.startswith("cuda") else platform.processor()})
    result = {"schema_version": 2, "scope": f"{task}-pilot-not-Core2K-gate", "config": vars(args),
              "split": metadata, **code,
              "job_id": os.environ.get("SLURM_JOB_ID"), "hostname": platform.node(), "versions": versions,
              "device": device, "results": records}
    result["retrieval_checks"] = retrieval_checks
    result["retrieval_tie_rule"] = "declared original source row ID" if source_ties else "source pool position"
    result["baseline_selection"] = baseline_selection
    result["inner_tuning"] = tuning
    result["candidate_arm"] = candidate_arm
    result["batch32_sampling"] = {"seed": args.seed, "positions": [positions.tolist() for positions in batch_positions],
                                  "requests_per_batch": 32, "batches": len(batch_positions)}
    result["probability_normalization"] = "float64_rows" if classification else "none"
    result["excluded_arms"] = {"numeric": "Explicit --skip-numeric; not part of required mixed-feature baseline set"} if getattr(args, "skip_numeric", False) else {}
    if args.backend == "kumo":
        result["backend_execution"] = {"mode": "local-cached", "num_estimators": 8,
            "estimator_batch_size": 1, "size": args.kumo_size, "regression_summary": args.regression_summary}
    elif args.backend == "tabpfn":
        result["backend_execution"] = {"mode": args.tabpfn_fit_mode, "num_estimators": 8,
            "auto_scale_n_estimators": False, "regression_summary": "mean"}
    elif args.backend == "causilo":
        result["backend_execution"] = {"mode": args.model_mode, "use_kv_cache": True, "model_version": "1.5"}
    result["checkpoint_sha256"] = digest(Path(args.checkpoint)) if args.checkpoint else None
    if args.checkpoint:
        model_config = Path(args.checkpoint).with_name("config.json")
        result["checkpoint_config_sha256"] = digest(model_config) if model_config.exists() else None
    (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--smoke", action="store_true")
    source.add_argument("--bundle")
    parser.add_argument("--backend", choices=("demo", "causilo", "kumo", "tabpfn"), default="causilo")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--code-revision", help="Frozen source commit when running a packed source tree or wheel without .git")
    parser.add_argument("--task", choices=("regression", "binary", "multiclass"), help="Smoke task or explicit bundle task check")
    parser.add_argument("--reuse-model", action="store_true", help="Reuse resident Causilo weights across context refits")
    parser.add_argument("--checkpoint", help="Explicit approved task checkpoint file; hash recorded")
    parser.add_argument("--checkpoint-sha256", help="Expected approved checkpoint hash (required for Kumo/TabPFN)")
    parser.add_argument("--kumo-size", choices=("small", "medium", "large"), default="small")
    parser.add_argument("--regression-summary", choices=("mean", "median"), default="mean", help="Kumo quantile reduction")
    parser.add_argument("--tabpfn-fit-mode", choices=("fit_with_cache", "fit_preprocessors"), default="fit_with_cache")
    parser.add_argument("--preflight-query-limit", type=int, help="Explicit diagnostic subset; never eligible as full official-split evidence")
    parser.add_argument("--batch32-batches", type=int, default=10, help="Separate paired full-size batch32 timing samples; official quality still covers all test rows")
    parser.add_argument("--amortized-requests", type=int, choices=(0, 1000), default=0, help="Measure a separate actual 1000-request amortization run (use Pool for long runs)")
    parser.add_argument("--embedding-columns", nargs="*", default=[], help="Provided numeric embedding feature columns, compared by cosine distance")
    parser.add_argument("--include-bank", action="store_true", help="Measure the unverified finite cached hybrid-context bank")
    parser.add_argument("--bank-global-fraction", type=float, default=0.0, help="Prespecified seeded global row reserve within each K-row bank context")
    parser.add_argument("--bank-size", type=int, default=8, help="Prespecified maximum resident contexts, trained from source rows")
    parser.add_argument("--candidate-arm", choices=("mixed", "hybrid", "bank"), default="mixed", help="Prespecified candidate; never choose on outer scores")
    parser.add_argument("--include-hybrid", action="store_true", help="Measure the unverified geometry/leaf RRF candidate")
    parser.add_argument("--fusion-weight", type=float, default=0.5, help="Prespecified mixed-rank weight; never tune on outer labels")
    parser.add_argument("--include-leaf", action="store_true", help="Also measure the pinned CatBoost leaf selector")
    parser.add_argument("--tune-selectors", action="store_true", help="Tune modality/fusion weights on source-derived inner folds only")
    parser.add_argument("--select-baseline", action="store_true", help="Fresh-fit fixed/mixed/leaf on source-derived inner validation")
    parser.add_argument("--skip-numeric", action="store_true", help="Omit the optional numeric-only reference arm")
    parser.add_argument("--model-mode", choices=("light", "default"), default="light")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--k", type=int, default=64)
    parser.add_argument("--pool-rows", type=int, default=512)
    parser.add_argument("--queries", type=int, default=32)
    parser.add_argument("--target", default="target")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.batch32_batches < 1:
        parser.error("Measure at least one batch32 request")
    if args.queries < 1 or args.k < 1:
        parser.error("Use at least one query and a positive k.")
    run(args)


if __name__ == "__main__":
    main()
