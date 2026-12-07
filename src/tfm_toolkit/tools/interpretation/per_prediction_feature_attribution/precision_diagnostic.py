"""Bounded, isolated Causilo CUDA batch-parity diagnostics; no attribution timing.

Run under the launcher's external 900-second timeout. Each configuration has
its own subprocess, fit and CUDA context. A measured parity failure is a valid
negative experiment, not a code failure or a compatibility/adoption pass.
"""

import argparse
from contextlib import nullcontext
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
import traceback

import numpy as np
import pandas as pd

from tfm_toolkit.backends.attribution import prepare_attribution_backend
from . import ReplacementGame
from .execution import execution_identity, verify_source
from .model_smoke import MODEL_OPTIONS, SEED, _save, fixtures

POLICIES = ("native", "strict_gemm", "strict_math")
RTOL, ATOL = 1e-5, 1e-6
MODULE = "tfm_toolkit.tools.interpretation.per_prediction_feature_attribution.precision_diagnostic"


def mixed_rows(background, query):
    """Reproduce validate_batch_game's exact 16 masks/donors and row ordering."""
    game = ReplacementGame(lambda rows: None, background, query)
    rng = np.random.default_rng(SEED)
    masks = [0, 2**game.n_features - 1]
    for _ in range(14):
        masks.append(sum(1 << j for j, present in enumerate(rng.integers(0, 2, game.n_features)) if present))
    donors = rng.integers(0, len(background), size=16)
    rows = pd.concat([game.masked_rows(mask).iloc[[donor]]
                      for mask, donor in zip(masks, donors)], ignore_index=True)
    return rows, {"seed": SEED, "masks_hex": [hex(mask) for mask in masks],
                  "donor_positions": donors.tolist(), "columns": list(rows.columns),
                  "dtypes": [str(t) for t in rows.dtypes], "rows": rows.to_dict(orient="list")}


def comparison(observed, expected):
    observed, expected = np.asarray(observed, dtype=float), np.asarray(expected, dtype=float)
    if observed.shape != expected.shape or observed.ndim != 1 or not np.isfinite([observed, expected]).all():
        raise ValueError("Parity vectors must be aligned, finite one-dimensional arrays.")
    absolute = np.abs(observed - expected)
    passed = np.isclose(observed, expected, rtol=RTOL, atol=ATOL)
    return {"passed": bool(passed.all()), "rtol": RTOL, "atol": ATOL,
            "observed": observed.tolist(), "reference": expected.tolist(),
            "absolute_errors": absolute.tolist(), "within_tolerance": passed.tolist(),
            "max_absolute_error": float(absolute.max()),
            "max_relative_error": float((absolute / np.maximum(np.abs(expected), 1e-12)).max())}


def score(predict, rows, size):
    start = perf_counter()
    values = []
    for first in range(0, len(rows), size):
        part = rows.iloc[first:first + size].reset_index(drop=True)
        output = predict(part)
        if not isinstance(output, pd.Series) or not output.index.equals(part.index):
            raise ValueError("Scalar output must be a Series aligned to the requested rows.")
        array = output.to_numpy(dtype=float)
        if array.shape != (len(part),) or not np.isfinite(array).all():
            raise ValueError("Scalar output must contain one finite value per row.")
        values.extend(array.tolist())
    return np.asarray(values), {"elapsed_ms": (perf_counter() - start) * 1000,
                                "requests": (len(rows) + size - 1) // size,
                                "scored_rows": len(rows), "batch_size": size}


def parity_checks(predict, rows, save_progress=lambda result: None):
    singleton, cost = score(predict, rows, 1)
    result = {"singleton_values": singleton.tolist(), "singleton_cost": cost, "checks": {}}
    save_progress(result)
    for size in (2, 4, 8, 16):
        observed, cost = score(predict, rows, size)
        result["checks"][f"partition_{size}"] = {**comparison(observed, singleton), **cost}
        save_progress(result)
    reversed_values, cost = score(predict, rows.iloc[::-1], 16)
    result["checks"]["reverse_16_restored"] = {**comparison(reversed_values[::-1], singleton), **cost}
    save_progress(result)
    repeated, cost = score(predict, pd.concat([rows, rows], ignore_index=True), 32)
    result["checks"]["repeat_32"] = {**comparison(repeated, np.tile(singleton, 2)), **cost}
    save_progress(result)
    sentinels = [0, 1, 7, 15]
    repeated, cost = score(predict, rows.iloc[sentinels], 1)
    result["checks"]["repeat_four_singletons"] = {
        **comparison(repeated, singleton[sentinels]), "positions": sentinels, **cost}
    result["all_checks_within_tolerance"] = all(check["passed"] for check in result["checks"].values())
    save_progress(result)
    return result


def padding_audit(predict, rows, native_singleton, save_progress=lambda result: None):
    """Test fixed-shape own games, separately from the native singleton game.

    Each canonical prediction repeats one input N times and takes slot zero.
    Mixed/reversed dispatches append their last real row to reach the same N.
    These are new explicit dispatch modes: agreement here cannot establish
    agreement with the original native one-row predictions or any speed claim.
    """
    if len(rows) != 16:
        raise ValueError("The bounded padding audit requires exactly 16 mixed inputs.")
    native_singleton = np.asarray(native_singleton, dtype=float)
    if native_singleton.shape != (16,) or not np.isfinite(native_singleton).all():
        raise ValueError("Expected the saved 16-value native singleton vector.")
    result = {"scope": "fixed-native-shape padding own-game conformance only",
              "distinct_from_original_singleton_dispatch": True,
              "scalar_target": "same fixed scalar/class as the native diagnostic; no class rebinding",
              "rtol": RTOL, "atol": ATOL, "compatibility_or_latency_claim": False,
              "shapes": [{"native_batch_rows": n, "status": "not_run", "canonical": []}
                         for n in (32, 256)]}
    save_progress(result)
    for shape in result["shapes"]:
        n = shape["native_batch_rows"]
        shape["status"] = "measuring_canonical_references"
        references = []
        for position in range(16):
            start = perf_counter()
            duplicate = rows.iloc[np.repeat(position, n)].reset_index(drop=True)
            values, cost = score(predict, duplicate, n)
            elapsed = (perf_counter() - start) * 1000
            first = float(values[0])
            references.append(first)
            shape["canonical"].append({"position": position, "first_slot_value": first,
                "all_native_values": values.tolist(), "native_cost": cost,
                "dispatch_including_padding_ms": elapsed,
                "duplicate_positions_within_tolerance": bool(np.isclose(values, first, rtol=RTOL, atol=ATOL).all()),
                "duplicate_position_max_absolute_error": float(np.abs(values - first).max())})
            save_progress(result)
        shape["canonical_values"] = references
        shape["padded_original_prediction_for_fixed_target"] = references[1]
        shape["delta_from_original_native_singleton"] = comparison(references, native_singleton)
        shape["status"] = "measuring_mixed_and_reversed_dispatch"
        positions = np.r_[np.arange(16), np.repeat(15, n - 16)]
        for label, inputs, restore in (("mixed_padded", rows, False),
                                       ("reversed_padded_restored", rows.iloc[::-1].reset_index(drop=True), True)):
            start = perf_counter()
            padded = inputs.iloc[positions].reset_index(drop=True)
            values, cost = score(predict, padded, n)
            elapsed = (perf_counter() - start) * 1000
            observed = values[:16][::-1] if restore else values[:16]
            shape[label] = {**comparison(observed, references), "all_native_values": values.tolist(),
                            "native_cost": cost, "dispatch_including_padding_ms": elapsed}
            save_progress(result)
        costs = [item["native_cost"] for item in shape["canonical"]]
        costs += [shape[label]["native_cost"] for label in ("mixed_padded", "reversed_padded_restored")]
        shape["native_cost_including_all_padding"] = {
            "requests": sum(cost["requests"] for cost in costs),
            "scored_rows": sum(cost["scored_rows"] for cost in costs)}
        shape["duplicate_position_max_absolute_error"] = max(
            item["duplicate_position_max_absolute_error"] for item in shape["canonical"])
        shape["own_game_within_tolerance"] = (
            all(item["duplicate_positions_within_tolerance"] for item in shape["canonical"])
            and shape["mixed_padded"]["passed"] and shape["reversed_padded_restored"]["passed"])
        shape["status"] = "completed"
        save_progress(result)
    return result


def _optional_flag(owner, name):
    try:
        return getattr(owner, name)
    except AttributeError:
        return None


def precision_snapshot(torch):
    matmul = torch.backends.cuda.matmul
    return {"fp32_precision": torch.backends.fp32_precision,
            "cuda_matmul_fp32_precision": matmul.fp32_precision,
            "cudnn_fp32_precision": torch.backends.cudnn.fp32_precision,
            "allow_fp16_reduced_precision_reduction": matmul.allow_fp16_reduced_precision_reduction,
            "allow_bf16_reduced_precision_reduction": matmul.allow_bf16_reduced_precision_reduction,
            "allow_fp16_reduced_precision_reduction_split_k": _optional_flag(matmul, "allow_fp16_reduced_precision_reduction_split_k"),
            "allow_bf16_reduced_precision_reduction_split_k": _optional_flag(matmul, "allow_bf16_reduced_precision_reduction_split_k"),
            "allow_fp16_accumulation": matmul.allow_fp16_accumulation,
            "sdpa": {name: getattr(torch.backends.cuda, name)() for name in
                     ("flash_sdp_enabled", "mem_efficient_sdp_enabled", "math_sdp_enabled", "cudnn_sdp_enabled")
                     if hasattr(torch.backends.cuda, name)}}


def configure_precision(torch, policy):
    """Only public Torch controls; no SDK precision/autocast/kernel patching."""
    if policy not in POLICIES:
        raise ValueError("Unknown precision policy.")
    before = precision_snapshot(torch)
    assignments = {}
    if policy != "native":
        torch.backends.fp32_precision = "ieee"
        torch.backends.cuda.matmul.fp32_precision = "ieee"
        torch.backends.cudnn.fp32_precision = "ieee"
        matmul = torch.backends.cuda.matmul
        for name in ("allow_fp16_reduced_precision_reduction", "allow_bf16_reduced_precision_reduction"):
            try:
                setattr(matmul, name, (False, False))
                assignments[name] = "tuple_no_reduction_no_split_k"
            except (TypeError, ValueError, RuntimeError):
                setattr(matmul, name, False)
                assignments[name] = "boolean_only_split_k_not_controlled"
        matmul.allow_fp16_accumulation = False
    return {"policy": policy, "before": before, "after": precision_snapshot(torch),
            "reduction_assignment_api": assignments,
            "sdk_precision_override": False,
            "note": "Causilo still applies its own FP16 autocast/BF16 projection policy."}


def worker(args):
    path = Path(args.output)
    payload = {"task": args.task, "cache": args.cache == "on", "policy": args.policy,
               "scope": "precision/cache batch-parity diagnostic only", "status": "started",
               "acceptance": "not_assessed", "seed": SEED, "phase": "source_and_execution"}
    try:
        payload["source"] = verify_source(args.commit, args.source_sha256)
        payload.update(execution_identity("studio", args.execution_id))
        payload["phase"] = "cuda_probe"
        import torch
        payload["runtime_probe"] = {"cuda_available": torch.cuda.is_available(),
            "cuda_device_count": torch.cuda.device_count(), "torch_version": torch.__version__,
            "torch_cuda_version": torch.version.cuda, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}
        print(json.dumps({"configuration_probe": payload["runtime_probe"], "task": args.task,
                          "cache": args.cache, "policy": args.policy}), flush=True)
        _save(path, payload)
        if not payload["runtime_probe"]["cuda_available"] or payload["runtime_probe"]["cuda_device_count"] != 1:
            raise RuntimeError("Diagnostic requires exactly one accessible allocated CUDA device.")
        if version("causilo") != "1.5.1":
            raise RuntimeError("Diagnostic requires causilo==1.5.1.")
        payload["versions"] = {p: version(p) for p in ("causilo", "torch", "numpy", "pandas")}
        try:
            payload["versions"]["triton"] = version("triton")
        except PackageNotFoundError:
            payload["versions"]["triton"] = None
        payload["device"] = torch.cuda.get_device_name(0)
        payload["device_capability"] = list(torch.cuda.get_device_capability(0))
        payload["native_bf16_supported"] = torch.cuda.is_bf16_supported(including_emulation=False)
        payload["phase"] = "public_precision_policy"
        payload["precision"] = configure_precision(torch, args.policy)
        if args.policy == "strict_math":
            from torch.nn.attention import SDPBackend, sdpa_kernel
            context_manager = sdpa_kernel(SDPBackend.MATH)
        else:
            context_manager = nullcontext()
        with context_manager:
            payload["precision"]["during_fit_and_predict"] = precision_snapshot(torch)
            task, context, labels, query = next(item for item in fixtures() if item[0] == args.task)
            options = {**MODEL_OPTIONS, "use_kv_cache": args.cache == "on"}
            payload["phase"] = "fresh_model_fit"
            _save(path, payload)
            torch.cuda.reset_peak_memory_stats()
            start = perf_counter()
            prepared = prepare_attribution_backend("causilo", task, context, labels,
                                                    device="cuda", seed=SEED, **options)
            payload["precision"]["after_fit"] = precision_snapshot(torch)
            payload["model_setup_seconds"] = perf_counter() - start
            payload["model"] = prepared.provenance
            scalar = prepared.scalar_for(query)
            payload["original_prediction"] = float(scalar(query).iloc[0])
            payload["class_index"], payload["class_label"] = scalar.class_index, scalar.class_label
            rows, payload["mixed_input"] = mixed_rows(context.iloc[:32], query)
            payload["phase"] = "measuring_saved_mixed_rows"
            def save_progress(result):
                payload["measurements"] = result
                _save(path, payload)
            measured = parity_checks(scalar, rows, save_progress)
            payload["original_prediction_check"] = comparison(
                [measured["singleton_values"][1]], [payload["original_prediction"]])
            payload["all_checks_within_tolerance"] = (measured["all_checks_within_tolerance"]
                and payload["original_prediction_check"]["passed"])
            payload["native_parity_measurement_status"] = "completed"
            if args.policy == "native" and args.cache == "on":
                payload["phase"] = "fixed_native_shape_padding_own_game_audit"
                def save_padding(result):
                    payload["padding_dispatch_audit"] = result
                    _save(path, payload)
                padding_audit(scalar, rows, measured["singleton_values"], save_padding)
            payload["native_requests"], payload["native_scored_rows"] = prepared.requests, prepared.scored_rows
            payload["precision"]["after_predict"] = precision_snapshot(torch)
            payload["peak_cuda_bytes"] = torch.cuda.max_memory_allocated()
        payload.update(status="completed", phase="finished")
        _save(path, payload)
        return 0  # A measured negative parity result is still a completed experiment.
    except Exception as error:
        payload["status"] = "setup_or_execution_failed"
        payload["failure"] = {"phase": payload["phase"], "reason": f"{type(error).__name__}: {error}",
                              "traceback": traceback.format_exc()}
        _save(path, payload)
        return 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--source-sha256")
    parser.add_argument("--execution-id")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--task", choices=("regression", "classification"))
    parser.add_argument("--cache", choices=("on", "off"))
    parser.add_argument("--policy", choices=POLICIES)
    parser.add_argument("--configuration-timeout", type=float, default=65)
    parser.add_argument("--time-budget-seconds", type=float, default=780)
    args = parser.parse_args()
    path = Path(args.output)
    if path.exists():
        parser.error("Output exists; choose a new diagnostic path.")
    path.parent.mkdir(parents=True, exist_ok=True)
    if args.worker:
        if not args.task or not args.cache or not args.policy:
            parser.error("Worker requires task, cache and policy.")
        raise SystemExit(worker(args))
    if not 0 < args.configuration_timeout <= 120 or not 0 < args.time_budget_seconds <= 840:
        parser.error("Require a positive configuration timeout<=120s and total internal budget<=840s.")
    payload = {"scope": "12 isolated precision/cache diagnostic configurations; no fidelity/speed acceptance",
               "acceptance": "not_assessed", "source": verify_source(args.commit, args.source_sha256),
               **execution_identity("studio", args.execution_id),
               "configuration_timeout_seconds": args.configuration_timeout,
               "internal_time_budget_seconds": args.time_budget_seconds, "configurations": []}
    payload["configurations"] = [{"task": task, "cache": cache == "on", "policy": policy,
        "path": str(path.with_name(f"{path.stem}-{task}-{cache}-{policy}.json")), "status": "not_run"}
        for policy in POLICIES for cache in ("on", "off") for task in ("regression", "classification")]
    _save(path, payload)
    deadline = perf_counter() + args.time_budget_seconds
    for record in payload["configurations"]:
        task, policy = record["task"], record["policy"]
        cache = "on" if record["cache"] else "off"
        child_path = Path(record["path"])
        remaining = deadline - perf_counter()
        if remaining <= 0:
            record.update(status="not_run_time_budget", reason="Internal bounded diagnostic deadline reached.")
            _save(path, payload)
            continue
        if child_path.exists():
            raise ValueError(f"Diagnostic child output already exists: {child_path}")
        record["status"] = "running"
        _save(path, payload)
        command = [sys.executable, "-m", MODULE, "--worker", "--task", task,
                   "--cache", cache, "--policy", policy, "--output", str(child_path),
                   "--commit", args.commit]
        for flag, value in (("--source-sha256", args.source_sha256), ("--execution-id", args.execution_id)):
            if value is not None:
                command.extend([flag, value])
        try:
            # run() kills and waits for a timed-out child before returning;
            # no configuration overlaps another model/CUDA process.
            completed = subprocess.run(command, timeout=min(args.configuration_timeout, remaining))
            record["returncode"] = completed.returncode
            record["status"] = "child_finished" if completed.returncode == 0 else "child_failed"
        except subprocess.TimeoutExpired:
            record["status"] = "configuration_timeout"
        if child_path.exists():
            child = json.loads(child_path.read_text())
            record["phase"] = child.get("phase")
            record["measurement_status"] = child.get("status")
            record["all_checks_within_tolerance"] = child.get("all_checks_within_tolerance")
            record["native_parity_measurement_status"] = child.get("native_parity_measurement_status")
            if "padding_dispatch_audit" in child:
                record["padding_own_game_checks"] = [{"native_batch_rows": item["native_batch_rows"],
                    "status": item["status"], "own_game_within_tolerance": item.get("own_game_within_tolerance"),
                    "delta_from_original_native_singleton": item.get("delta_from_original_native_singleton")}
                    for item in child["padding_dispatch_audit"]["shapes"]]
            record["failure"] = child.get("failure")
        _save(path, payload)
    payload["status"] = ("completed" if all(c["status"] == "child_finished"
                         and c.get("measurement_status") == "completed" for c in payload["configurations"])
                         else "incomplete_setup_or_time_budget")
    payload["measured_configurations"] = sum(c.get("measurement_status") == "completed" for c in payload["configurations"])
    _save(path, payload)
    print(f"Saved diagnostic matrix: {payload['measured_configurations']}/12 configurations measured; no compatibility claim.")
    if payload["status"] != "completed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
