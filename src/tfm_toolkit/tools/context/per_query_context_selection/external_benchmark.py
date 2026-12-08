"""Measure the native TabDPT retrieval reference separately from selector gates.

Reuses the source-verified split bundle and prediction artifact format. It does
not wrap TabDPT in toolkit context selectors or treat it as a Causilo baseline.
"""

import argparse
import json
import os
import platform
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from .gpu_benchmark import code_provenance, load_split, synchronize
from .metrics import score_predictions


def run(args, *, provider_factory=None):
    provenance = code_provenance(args)
    train, test, metadata = load_split(args)
    task = metadata.get("task_type", "regression")
    if args.task is not None and args.task != task:
        raise ValueError("Task must match the declared split.")
    if task not in ("regression", "binary", "multiclass"):
        raise ValueError("Unsupported task.")
    if len(test) < 1 or len(train) < 2:
        raise ValueError("This path requires at least one held-out row and two training rows.")
    y_train, y_test = train.pop(args.target), test.pop(args.target)
    classification = task != "regression"
    classes = metadata.get("classes") if classification else None
    if classification and (not isinstance(classes, list) or len(classes) < 2):
        raise ValueError("Classification requires explicit class order.")
    if args.amortized_requests not in (0, 1000):
        raise ValueError("Use zero or exactly 1000 amortization requests.")
    if args.batch32_batches < 1:
        raise ValueError("At least one batch32 timing sample is required.")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    if provider_factory is None:
        from .external_tabdpt import TabDPTReference
        provider_factory = TabDPTReference
    factory = provider_factory
    provider = factory(args.checkpoint, checkpoint_sha256=args.checkpoint_sha256,
        device=args.device, n_ensembles=8, seed=args.seed,
        compile=args.compile, flash=args.flash)
    synchronize(args.device)
    if args.device.startswith("cuda"):
        import torch
        torch.cuda.reset_peak_memory_stats(torch.device(args.device))
    started = perf_counter()
    provider.fit(train, y_train, task=task)
    synchronize(args.device)
    fit_ms = (perf_counter() - started) * 1000
    predict = (lambda frame: provider.predict_proba(frame, k=args.k).loc[:, classes]
               if classification else provider.predict(frame, k=args.k))
    synchronize(args.device)
    started = perf_counter()
    predict(test.iloc[:1])
    synchronize(args.device)
    warmup_ms = (perf_counter() - started) * 1000
    values, latencies, rows = [], [], []
    arm = "external_tabdpt"
    for position in range(len(test)):
        synchronize(args.device)
        started = perf_counter()
        prediction = predict(test.iloc[position:position + 1])
        synchronize(args.device)
        latency = (perf_counter() - started) * 1000
        value = prediction.iloc[0].tolist() if classification else float(prediction.iloc[0])
        if not np.isfinite(value).all():
            raise ValueError("Nonfinite external model prediction.")
        values.append(value)
        latencies.append(latency)
        rows.append({"arm": arm, "query_position": position, "target": float(y_test.iloc[position]),
            "prediction": json.dumps(value) if classification else value,
            "latency_ms": latency, "task_type": task,
            "classes": json.dumps(classes) if classification else "",
            "probability_normalization": "float64_rows" if classification else "none"})
    timing_rows = [{"arm": arm, "request_position": i, "query_position": i, "latency_ms": latency}
                   for i, latency in enumerate(latencies)]
    for request in range(len(latencies), 30):
        position = request % len(test)
        synchronize(args.device)
        started = perf_counter()
        predict(test.iloc[position:position + 1])
        synchronize(args.device)
        latency = (perf_counter() - started) * 1000
        latencies.append(latency)
        timing_rows.append({"arm": arm, "request_position": request, "query_position": position,
                            "latency_ms": latency})
    pd.DataFrame(timing_rows).to_csv(output / "latency-requests.csv", index=False)
    # Identical seeded sampling convention to the controlled backend workflow.
    rng = np.random.default_rng(args.seed)
    batches = [rng.choice(len(test), size=32, replace=len(test) < 32)
               for _ in range(args.batch32_batches)]
    batch_times, peer_independent = [], True
    for positions in batches:
        synchronize(args.device)
        started = perf_counter()
        batch = predict(test.iloc[positions])
        synchronize(args.device)
        batch_times.append((perf_counter() - started) * 1000)
        peer_independent &= bool(np.allclose(batch.to_numpy(float), np.asarray(values)[positions],
                                             rtol=1e-5, atol=1e-7))
    order_positions = np.arange(min(32, len(test)))
    reversed_prediction = predict(test.iloc[order_positions[::-1]]).to_numpy(float)[::-1]
    order_independent = bool(np.allclose(reversed_prediction, np.asarray(values)[order_positions],
                                       rtol=1e-5, atol=1e-7))
    predicted = (pd.DataFrame(values, index=y_test.index, columns=classes) if classification
                 else pd.Series(values, index=y_test.index))
    record = {**score_predictions(y_test, predicted, task=task, classes=classes),
        "requests": len(test), "timing_requests": len(latencies), "context_rows": min(args.k, len(train)),
        "backend_input_rows": len(train), "setup_ms": fit_ms, "warmup_ms": warmup_ms,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(torch.device(args.device)) if args.device.startswith("cuda") else None,
        "p95_single_query_ms": float(np.quantile(latencies, .95)), "batch32_ms": batch_times}
    if args.amortized_requests:
        timings = []
        synchronize(args.device)
        wall_start = perf_counter()
        for request in range(args.amortized_requests):
            position = request % len(test)
            synchronize(args.device)
            started = perf_counter()
            predict(test.iloc[position:position + 1])
            synchronize(args.device)
            timings.append({"arm": arm, "request_position": request, "query_position": position,
                            "latency_ms": (perf_counter() - started) * 1000})
        wall_ms = (perf_counter() - wall_start) * 1000
        record["actual_amortization"] = {"requests": args.amortized_requests,
            "wall_ms": wall_ms, "setup_plus_warmup_plus_requests_ms": fit_ms + warmup_ms + wall_ms,
            "amortized_ms_per_request": (fit_ms + warmup_ms + wall_ms) / args.amortized_requests}
        pd.DataFrame(timings).to_csv(output / "amortization-requests.csv", index=False)
    pd.DataFrame(rows).to_csv(output / "predictions.csv", index=False)
    result = {"schema_version": 2, "scope": "external-reference-not-controlled-selector-gate",
        **provenance, "config": vars(args), "split": metadata, "results": {arm: record},
        "candidate_arm": arm, "full_success_verified": False,
        "provider_fit_metadata": getattr(provider, "fit_metadata_", None),
        "checkpoint_sha256": args.checkpoint_sha256, "device": {"requested": args.device},
        "job_id": os.environ.get("SLURM_JOB_ID"), "hostname": platform.node(),
        "versions": {p: version(p) for p in ("tabdpt", "torch", "numpy", "pandas", "faiss-cpu")},
        "batch32_sampling": {"seed": args.seed, "positions": [p.tolist() for p in batches]},
        "query_checks": {"batch_peer_independent": peer_independent, "order_independent": order_independent, "order_check_positions": order_positions.tolist()},
        "reference_semantics": {"native_retrieval": True, "context_reduction": "retrieval",
            "faiss_metric": "l2", "source_row_id_tie_rule": False,
            "class_coverage_reservation": False, "eligibility_mask_supported": False,
            "preprocessing": "train-only toolkit categorical encoding; native SDK scaling/imputation/PCA"}}
    (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--bundle")
    source.add_argument("--smoke", action="store_true")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--code-revision", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--k", type=int, choices=(256, 512, 1024), default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--target", default="target")
    parser.add_argument("--task", choices=("regression", "binary", "multiclass"))
    parser.add_argument("--pool-rows", type=int, default=2048)
    parser.add_argument("--queries", type=int, default=32)
    parser.add_argument("--compile", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--flash", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--batch32-batches", type=int, default=10)
    parser.add_argument("--amortized-requests", type=int, choices=(0, 1000), default=1000)
    args = parser.parse_args()
    print(json.dumps(run(args), indent=2))


if __name__ == "__main__":
    main()
