"""Replay captured probabilities on the same private Pool allocation's CPUs.

No submission, transfer, model download or GPU inference occurs here. Three owned
workers get four disjoint CPUs each, an empty CUDA_VISIBLE_DEVICES, and one shared
remaining-time deadline. Each worker merges ONLY official attempt-0001 captures
whose original index hash is bound by the current dispatcher receipt, snapshots
the merged index into a NEW per-request output, and invokes the existing full
source-verifying benchmark CLI. Its process group contains both merge and replay
so long file scans remain terminable. The manager uses pool_runtime.run_logged's
bounded owned-group cleanup, with five seconds of TERM grace.

combined-summary.json keeps the actual requested backend report from each
benchmark summary (each child summary also describes absent backends). A complete
replay is not a passing criterion. Certification requires all three actual
backend reports, full coverage/method/source/partition gates, and their original
criterion statuses. No capture retry or calibration policy is selected here.
All probability arrays remain on disk until the existing one-record benchmark
stream reads them. Re-running requires a fresh request output directory.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, wait
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import threading
import time

from .benchmark import BACKENDS, _strict_json, read_official_manifest
from .pool import atomic_json, load_config
from .pool_merge import merge_indexes
from .provenance import job_identity
from .source import file_hash

MODULE = "tfm_toolkit.tools.decision.classification_probability_calibration."
CPUS_PER_BACKEND = 4
MAX_SECONDS = 8 * 3600
TERM_GRACE_SECONDS = 5
CLEANUP_RESERVE_SECONDS = 15
CERTIFICATION_FLAGS = ("full_manifest_attempted", "all_official_splits_scored",
                       "all_methods_completed", "official_partitions_verified",
                       "source_regimes_and_calibration_boundaries_verified")


def _read(path):
    return _strict_json(Path(path).read_bytes())


def _snapshot(path, content):
    """Immutable request-local snapshot, never overwrite preceding evidence."""
    with Path(path).open("xb") as stream:
        stream.write(content)
    return hashlib.sha256(content).hexdigest()


def select_sources(sweep_root, backend, expected):
    """Inspect lightweight official indexes and receipts, never probability rows."""
    sweep_root = Path(sweep_root).resolve(strict=True)
    sources, hashes, identities, errors = [], {}, set(), []
    by_dataset = {}
    for dataset, split in expected:
        by_dataset.setdefault(dataset, set()).add(split)
    for dataset, splits in sorted(by_dataset.items()):
        if not dataset or "/" in dataset or "\\" in dataset or dataset in (".", ".."):
            raise ValueError("Unsafe official dataset directory component.")
        directory = sweep_root / "capture" / backend / dataset / "attempt-0001"
        index = directory / "record-index.json"
        receipt_path = sweep_root / "receipts" / f"{backend}--{dataset}.json"
        if not index.exists():
            continue
        try:
            if not directory.resolve(strict=True).is_relative_to(sweep_root):
                raise ValueError("Capture directory escapes the sweep root.")
            receipt = _read(receipt_path)
            if receipt.get("state") not in ("attempted", "incomplete", "interrupted"):
                raise ValueError("Dispatch receipt is not terminal; capture may still be changing.")
            if (receipt["task"]["backend"] != backend or receipt["task"]["dataset"] != dataset
                    or set(receipt["task"]["splits"]) != splits):
                raise ValueError("Dispatch receipt task differs from the official dataset task.")
            bound_path = (sweep_root / receipt["capture_path"]).resolve(strict=True)
            if bound_path != directory.resolve(strict=True):
                raise ValueError("Dispatch receipt binds a different attempt directory.")
            checksum = receipt.get("coverage", {}).get("index_sha256")
            if not isinstance(checksum, str) or not re.fullmatch(r"[0-9a-f]{64}", checksum):
                raise ValueError("Dispatch receipt lacks a frozen original index hash.")
            content = index.read_bytes()
            if hashlib.sha256(content).hexdigest() != checksum:
                raise ValueError("Original capture index differs from its dispatch receipt hash.")
            parsed = _strict_json(content)
            keys = [(entry["backend"], entry["dataset"], entry["split_id"])
                    for entry in parsed["records"]]
            allowed = {(backend, dataset, split) for split in splits}
            if len(keys) != len(set(keys)) or not set(keys).issubset(allowed):
                raise ValueError("Original index has duplicate/unexpected official identities.")
            if not keys:
                continue
            sources.append(directory)
            hashes[str(directory.resolve(strict=True))] = checksum
            identities.update(keys)
        except (OSError, ValueError, TypeError, KeyError) as error:
            errors.append({"backend": backend, "dataset": dataset,
                           "reason": f"{type(error).__name__}: {error}"})
    missing = sorted((backend, dataset, split) for dataset, split in expected
                     if (backend, dataset, split) not in identities)
    return sources, hashes, {"backend": backend, "expected_official_splits": len(expected),
        "indexed_capture_records": len(identities), "missing_official_splits": len(missing),
        "missing_identities": [dict(zip(("backend", "dataset", "split_id"), key)) for key in missing],
        "source_index_hashes": hashes, "source_errors": errors, "error_count": len(errors)}


def benchmark_command(config, backend, capture_root, output, source_commit):
    command = [config["backends"][backend]["python"], "-u", "-m", MODULE + "benchmark",
               "--capture-dir", str(capture_root), "--output", str(output),
               "--source-commit", source_commit, "--seed", "19"]
    for key in ("official_splits", "asset_root", "metadata", "metadata_sha256", "metadata_revision"):
        command += ["--" + key.replace("_", "-"), str(config[key])]
    return command


def backend_worker(config, sweep_root, output, backend, source_commit, *, execute=subprocess.call):
    """Merge and benchmark inside an owned CPU process group, not manager threads."""
    output = Path(output)
    expected = read_official_manifest(config["official_splits"])
    sources, hashes, selected = select_sources(sweep_root, backend, expected)
    atomic_json(output / "source-selection.json", selected)
    if not sources:
        atomic_json(output / "worker-receipt.json", {"state": "missing_inputs", **selected})
        return 2
    capture_root = Path(sweep_root) / "capture" / backend
    merge_report = merge_indexes(capture_root, sources, expected,
                                 expected_index_hashes=hashes, require_full=False)
    index_content = (capture_root / "record-index.json").read_bytes()
    index_hash = _snapshot(output / "merged-index.json", index_content)
    merge_hash = _snapshot(output / "merge-report.json", (capture_root / "merge-report.json").read_bytes())
    command = benchmark_command(config, backend, capture_root, output / "benchmark", source_commit)
    receipt = {"state": "replaying", **selected, "merged_index_sha256": index_hash,
               "merge_report_sha256": merge_hash, "command": command,
               "capture_status_counts": merge_report["status_counts"]}
    atomic_json(output / "worker-receipt.json", receipt)
    # The nested CLI inherits this worker's CPU affinity and owned process group.
    # The CPU manager, not another independent timer, bounds the whole stage.
    code = execute(command)
    receipt.update(state="completed" if code == 0 else "error", exit_code=code)
    atomic_json(output / "worker-receipt.json", receipt)
    return code


def worker_environment(request_id):
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["NUMS_REQUEST_ID"] = request_id
    env["SLURM_CPUS_PER_TASK"] = str(CPUS_PER_BACKEND)
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "ARROW_NUM_THREADS"):
        env[name] = str(CPUS_PER_BACKEND)
    return env


def full_certification(report):
    return (isinstance(report, dict)
            and all(report.get(flag) is True for flag in CERTIFICATION_FLAGS)
            and report.get("attempted_datasets") == report.get("expected_datasets") == 98
            and report.get("attempted_splits") == report.get("expected_splits") == 1446
            and report.get("successful_splits_by_budget", {}).get("full") == 1446)


def collect_backend(output, backend, *, error=None, exit_code=None):
    output = Path(output)
    result = {"state": "error", "report": None,
              "missing_official_splits": None, "error_count": 0, "errors": [],
              "full_certification_gates": False}
    for name in ("source-selection", "worker-receipt"):
        path = output / f"{name}.json"
        if path.exists():
            payload = _read(path)
            result.update({key: payload[key] for key in ("state", "indexed_capture_records",
                "missing_official_splits", "capture_status_counts", "merged_index_sha256") if key in payload})
            if name == "source-selection":
                result["source_errors"] = payload["source_errors"]
                result["errors"].extend(payload["source_errors"])
            result[name.replace("-", "_") + "_sha256"] = file_hash(path)
    if error:
        result.update(state="interrupted" if error == "interrupted" else "error")
        result["errors"].append({"backend": backend, "reason": error})
    result["exit_code"] = exit_code
    try:
        if error is None and exit_code == 0 and result["state"] == "completed":
            summary_path = output / "benchmark" / "summary.json"
            reproduction_path = output / "benchmark" / "reproduction.json"
            summary, reproduction = _read(summary_path), _read(reproduction_path)
            expected_hash = result["merged_index_sha256"]
            if (reproduction.get("index_sha256") != expected_hash
                    or file_hash(output / "merged-index.json") != expected_hash):
                raise ValueError("Replay index differs from its immutable request snapshot.")
            report = summary["backends"][backend]
            if not isinstance(report, dict):
                raise ValueError("Replay summary lacks the requested backend report.")
            result.update(report=report, summary_sha256=file_hash(summary_path),
                          reproduction_sha256=file_hash(reproduction_path),
                          full_certification_gates=full_certification(report))
            failures_path = output / "benchmark" / "failures.json"
            if failures_path.exists():
                result["benchmark_failure_events"] = len(_read(failures_path))
                result["failures_sha256"] = file_hash(failures_path)
        elif error is None and result["state"] != "missing_inputs":
            result.update(state="error")
            result["errors"].append({"backend": backend, "reason": f"Replay worker exit code {exit_code}."})
    except (OSError, ValueError, TypeError, KeyError) as failure:
        result.update(state="error", report=None, full_certification_gates=False)
        result["errors"].append({"backend": backend, "reason": f"{type(failure).__name__}: {failure}"})
    result["error_count"] = len(result["errors"])
    return result


def combine_reports(backends, *, request_id, source_commit, interrupted=False):
    complete = all(backends.get(backend, {}).get("state") == "completed"
                   and isinstance(backends[backend].get("report"), dict) for backend in BACKENDS)
    gates = not interrupted and complete and all(backends[b].get("full_certification_gates") is True
                             and full_certification(backends[b].get("report"))
                             and backends[b].get("missing_official_splits") == 0
                             and backends[b].get("error_count") == 0 for b in BACKENDS)
    statuses = [backends[b]["report"].get("criterion_status") for b in BACKENDS] if gates else []
    criterion = ("met" if all(status == "met" for status in statuses) else "not_met") \
        if gates and all(status in ("met", "not_met") for status in statuses) else "unverified"
    missing = [backends.get(b, {}).get("missing_official_splits") for b in BACKENDS]
    return {"schema_version": 1, "request_id": request_id, "source_commit": source_commit,
            "criterion_status": criterion, "replay_complete": complete,
            "continuation_required": interrupted or not gates,
            "interrupted": interrupted, "all_certification_gates": gates,
            "missing_capture_splits": sum(missing) if all(v is not None for v in missing) else None,
            "error_count": sum(backends.get(b, {}).get("error_count", 0) for b in BACKENDS),
            "errors": [error for b in BACKENDS for error in backends.get(b, {}).get("errors", [])],
            "benchmark_failure_events": sum(backends.get(b, {}).get("benchmark_failure_events", 0)
                                             for b in BACKENDS),
            "backends": backends,
            "note": "Replay completion and attempted capture coverage do not prove the success criterion."}


def run_cpu(config_path, sweep_root, output, source_commit, request_id, seconds, *, runner=None):
    config = load_config(config_path)
    if config["source_commit"] != source_commit:
        raise ValueError("CPU request source differs from the frozen capture configuration.")
    job_identity(request_id)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    if runner is None:
        from .pool_runtime import run_logged
        runner = run_logged
    stop_event = threading.Event()
    previous = {}
    started = time.monotonic()
    deadline = started + seconds
    def stop(signum, frame):
        stop_event.set()
    for sig in (signal.SIGINT, signal.SIGTERM):
        previous[sig] = signal.signal(sig, stop)
    reports = {}
    try:
        if not hasattr(os, "sched_getaffinity"):
            raise RuntimeError("CPU replay requires the Pool's Linux CPU affinity allocation.")
        cpus = sorted(os.sched_getaffinity(0))
        if len(cpus) < len(BACKENDS)*CPUS_PER_BACKEND:
            raise RuntimeError("CPU replay needs twelve allocated CPUs for three disjoint workers.")
        def replay(backend, rows):
            directory = output / backend
            directory.mkdir()
            command = [config["backends"][backend]["python"], "-u", "-m", MODULE+"pool_cpu_replay",
                       "--worker", backend, "--cpu-list", ",".join(map(str, rows)),
                       "--config", str(config_path), "--sweep-root", str(sweep_root),
                       "--output", str(directory), "--source-commit", source_commit,
                       "--request-id", request_id, "--seconds", str(seconds)]
            receipt = {"backend": backend, "command": command, "cpus": rows,
                       "request_id": request_id, "source_commit": source_commit,
                       "cuda_visible_devices": "", "state": "starting"}
            atomic_json(directory / "manager-receipt.json", receipt)
            code, error = None, None
            try:
                left = deadline-time.monotonic()-CLEANUP_RESERVE_SECONDS
                if left <= 0 or stop_event.is_set():
                    raise RuntimeError("CPU request has no remaining bounded work window.")
                code = runner(command, directory / "worker.log", cwd=Path.cwd(),
                              env=worker_environment(request_id), timeout=left,
                              stop_event=stop_event, term_grace=TERM_GRACE_SECONDS)
            except Exception as failure:
                error = "interrupted" if stop_event.is_set() else f"{type(failure).__name__}: {failure}"
            receipt.update(state="completed" if code == 0 and error is None else "error",
                           exit_code=code, error=error)
            atomic_json(directory / "manager-receipt.json", receipt)
            result = collect_backend(directory, backend, error=error, exit_code=code)
            result["manager_receipt_sha256"] = file_hash(directory / "manager-receipt.json")
            print(json.dumps({"event": "cpu_replay_terminal", "backend": backend,
                              "state": result["state"], "criterion_status":
                              (result["report"] or {}).get("criterion_status", "unverified")}), flush=True)
            return result
        with ThreadPoolExecutor(max_workers=len(BACKENDS)) as executor:
            pending = {executor.submit(replay, backend, cpus[i*CPUS_PER_BACKEND:(i+1)*CPUS_PER_BACKEND]): backend
                       for i, backend in enumerate(BACKENDS)}
            while pending:
                if time.monotonic() >= deadline-CLEANUP_RESERVE_SECONDS:
                    stop_event.set()
                done, _ = wait(pending, timeout=.1)
                for future in done:
                    backend = pending.pop(future)
                    try:
                        reports[backend] = future.result()
                    except Exception as error:
                        reports[backend] = {"state": "error", "report": None, "error_count": 1,
                            "errors": [{"backend": backend, "reason": f"{type(error).__name__}: {error}"}]}
    except Exception as error:
        stop_event.set()
        for backend in BACKENDS:
            reports.setdefault(backend, {"state": "error", "report": None, "error_count": 1,
                "errors": [{"backend": backend, "reason": f"{type(error).__name__}: {error}"}]})
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    combined = combine_reports(reports, request_id=request_id, source_commit=source_commit,
                               interrupted=stop_event.is_set())
    combined.update(elapsed_seconds=time.monotonic()-started,
                    config_sha256=file_hash(config_path), seconds_budget=seconds)
    atomic_json(output / "combined-summary.json", combined)
    print(json.dumps({"event": "cpu_replay_finished", "criterion_status": combined["criterion_status"],
                      "replay_complete": combined["replay_complete"],
                      "continuation_required": combined["continuation_required"]}), flush=True)
    return combined


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sweep-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--request-id", required=True)
    parser.add_argument("--seconds", type=float, required=True)
    parser.add_argument("--worker", choices=BACKENDS, help=argparse.SUPPRESS)
    parser.add_argument("--cpu-list", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not math.isfinite(args.seconds) or not 0 < args.seconds <= MAX_SECONDS:
        parser.error("--seconds must be finite, positive, and at most 28800")
    if not re.fullmatch(r"[0-9a-f]{40}", args.source_commit):
        parser.error("--source-commit must be a full Git SHA")
    job_identity(args.request_id)
    if args.worker:
        if not hasattr(os, "sched_setaffinity") or not args.cpu_list:
            parser.error("Owned CPU worker requires Linux affinity and --cpu-list")
        rows = [int(value) for value in args.cpu_list.split(",")]
        if len(rows) != CPUS_PER_BACKEND or len(set(rows)) != CPUS_PER_BACKEND:
            parser.error("Owned worker requires exactly four distinct CPUs")
        os.sched_setaffinity(0, rows)
        config = load_config(args.config)
        if config["source_commit"] != args.source_commit:
            parser.error("Worker source differs from frozen capture config")
        raise SystemExit(backend_worker(config, args.sweep_root, args.output,
                                      args.worker, args.source_commit))
    combined = run_cpu(args.config, args.sweep_root, args.output, args.source_commit,
                       args.request_id, args.seconds)
    raise SystemExit(2 if combined["criterion_status"] == "unverified" else 0)


if __name__ == "__main__":
    main()
