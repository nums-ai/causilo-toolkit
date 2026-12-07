"""CPU-only official OpenML input preflight; metadata, not model evidence.

Run in an approved zero-GPU Studio job under an external 900-second timeout.
The unchanged workload loader validates the manifest, official split and input
sizes. Raw frames stay in memory/temporary OpenML cache and are not outputs.
"""

import argparse
import gc
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import re
import resource
import signal
import sys
from time import perf_counter

from .execution import execution_identity, verify_source
from .workload import load_task, manifest

CPU_COUNT = 4
ADDRESS_SPACE_BYTES = 48 * 1024**3
CLASS_COUNT_LIMIT = 64


def save(path, payload):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False, default=str) + "\n")
    temporary.replace(path)


def apply_cpu_limits():
    """Restrict only this isolated Linux process and its existing thread IDs."""
    if sys.platform != "linux" or not hasattr(os, "sched_getaffinity") or not hasattr(os, "sched_setaffinity"):
        raise RuntimeError("Input preflight requires an isolated Linux CPU job with affinity support.")
    allowed = sorted(os.sched_getaffinity(0))
    if len(allowed) < CPU_COUNT:
        raise RuntimeError("Input preflight requires at least four allocated logical CPUs.")
    selected = allowed[:CPU_COUNT]
    tids = sorted(int(value) for value in os.listdir("/proc/self/task") if value.isdecimal())
    changed = []
    for tid in tids:
        try:
            os.sched_setaffinity(tid, set(selected))
            changed.append(tid)
        except ProcessLookupError:
            # A library thread may exit while the task inventory is read.
            continue
    os.sched_setaffinity(0, set(selected))  # Future threads inherit this mask.
    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    existing = [value for value in (soft, hard) if value != resource.RLIM_INFINITY]
    effective = min([ADDRESS_SPACE_BYTES, *existing])
    if effective <= 0:
        raise RuntimeError("Existing address-space limits cannot support the input preflight.")
    resource.setrlimit(resource.RLIMIT_AS, (effective, effective))
    return {"cpu_count": CPU_COUNT, "cpu_affinity": selected, "initial_allowed_cpu_affinity": allowed,
            "existing_thread_ids_restricted": changed, "rlimit_as_bytes": effective,
            "requested_rlimit_as_bytes": ADDRESS_SPACE_BYTES,
            "initial_rlimit_as": [soft, hard], "scope": "this CPU-only process and its threads"}


def cache_directory(explicit=None):
    if explicit is None and not os.environ.get("TMPDIR"):
        raise RuntimeError("Set TMPDIR or an explicit temporary --cache path before loading raw inputs.")
    cache = Path(explicit) if explicit is not None else Path(os.environ["TMPDIR"]) / "attribution-openml-preflight"
    cache = cache.resolve()
    for name in ("NUMS_RESULT_DIR", "RESULT_DIR"):
        mount = os.environ.get(name)
        if mount and cache.is_relative_to(Path(mount).resolve()):
            raise ValueError("Raw OpenML cache must be outside the persistent result mount.")
    return cache


def input_summary(train, labels, donors, queries, problem_type):
    counts = {"rows": len(labels), "missing": int(labels.isna().sum()),
              "non_missing": int(labels.notna().sum()), "unique_non_missing": int(labels.nunique(dropna=True))}
    if problem_type != "regression":
        # Aggregated counts only: never serialize target labels or per-row values.
        class_counts = labels.value_counts(dropna=True)
        class_counts = class_counts[class_counts > 0]
        counts["class_counts_without_labels"] = [int(count) for count in class_counts.iloc[:CLASS_COUNT_LIMIT].tolist()]
        counts["class_count_limit"] = CLASS_COUNT_LIMIT
        counts["class_counts_truncated"] = len(class_counts) > CLASS_COUNT_LIMIT
    return {"train_shape": [int(value) for value in train.shape], "label_dtype": str(labels.dtype),
            "label_counts": counts, "donor_shape": [int(value) for value in donors.shape],
            "query_shape": [int(value) for value in queries.shape],
            "train_dtypes": [str(value) for value in train.dtypes],
            "donor_dtypes": [str(value) for value in donors.dtypes],
            "query_dtypes": [str(value) for value in queries.dtypes]}


def collect(rows, selected, cache, path, payload):
    by_name = {cell["dataset"]: cell for cell in payload["coverage"]}
    for row in rows:
        if row["dataset_name"] not in selected:
            continue
        cell = by_name[row["dataset_name"]]
        cell.update(status="started", stage="load_task")
        save(path, payload)
        start = perf_counter()
        train = labels = donors = queries = metadata = None
        try:
            train, labels, donors, queries, metadata = load_task(row, cache_directory=cache)
            cell["load_seconds"] = perf_counter() - start
            cell["stage"] = "input_metadata"
            cell.update(data=metadata, **input_summary(train, labels, donors, queries, row["problem_type"]))
            cell.update(status="completed", stage="finished")
        except Exception as error:
            cell.setdefault("load_seconds", perf_counter() - start)
            cell.update(status="failed", reason=f"{type(error).__name__}: {error}")
        finally:
            train = labels = donors = queries = metadata = None
            gc.collect()
            cell["task_seconds"] = perf_counter() - start
            save(path, payload)
    failed = [cell for cell in payload["coverage"] if cell["dataset"] in selected and cell["status"] != "completed"]
    payload["status"] = "failed" if failed else "completed_input_preflight"
    payload["selected_tasks_completed"] = sum(cell["dataset"] in selected and cell["status"] == "completed" for cell in payload["coverage"])
    save(path, payload)
    return not failed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", action="append")
    parser.add_argument("--manifest")
    parser.add_argument("--cache")
    parser.add_argument("--commit", required=True)
    parser.add_argument("--source-sha256", required=True)
    parser.add_argument("--execution-id", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    path = Path(args.output)
    if path.exists():
        parser.error("Output exists; choose a new input-preflight path.")
    if not re.fullmatch(r"[0-9a-f]{32}", args.execution_id) or not re.fullmatch(r"[0-9a-f]{64}", args.source_sha256):
        parser.error("Require the exact 32-hex Studio request ID and 64-hex source fingerprint.")
    source = verify_source(args.commit, args.source_sha256)
    execution = execution_identity("studio", args.execution_id)
    versions = {name: version(name) for name in ("openml", "numpy", "pandas")}
    if versions["openml"] != "0.15.1":
        raise RuntimeError("Input preflight requires openml==0.15.1.")
    rows = manifest(args.manifest)
    names = {row["dataset_name"] for row in rows}
    selected = set(args.dataset) if args.dataset else names
    if selected - names:
        parser.error("Unknown dataset selection.")
    payload = {"scope": "official_OpenML_input_metadata_preflight_only", "acceptance": "not_assessed_no_models_or_explanations",
        "source": source, "commit": args.commit, **execution, "requested_gpu_count": 0,
        "allocation_verification": "zero-GPU CPU allocation must match the external Studio receipt",
        "device": "cpu", "python": platform.python_version(), "versions": versions, "config": vars(args),
        "status": "started", "phase": "resource_limits", "selected_tasks": len(selected),
        "coverage": [{"dataset": row["dataset_name"], "task_id": int(row["task_id_str"]),
                      "exact_audit": int(row["num_features"]) <= 10,
                      "status": "not_run" if row["dataset_name"] in selected else "not_selected"} for row in rows]}
    path.parent.mkdir(parents=True, exist_ok=True)
    save(path, payload)
    def interrupted(signum, frame):
        raise KeyboardInterrupt("Studio input preflight received SIGTERM")
    previous = signal.signal(signal.SIGTERM, interrupted)
    try:
        payload["limits"] = apply_cpu_limits()
        cache = cache_directory(args.cache)
        payload["cache_directory"] = str(cache)
        payload["phase"] = "official_input_loads"
        save(path, payload)
        success = collect(rows, selected, cache, path, payload)
        payload["phase"] = "finished"
        save(path, payload)
    except KeyboardInterrupt as error:
        for cell in payload["coverage"]:
            if cell["status"] == "started":
                cell.update(status="failed", reason=f"KeyboardInterrupt: {error}")
        payload.update(status="interrupted", reason=f"KeyboardInterrupt: {error}")
        save(path, payload)
        raise SystemExit(130)
    except Exception as error:
        payload.update(status="setup_or_collection_failed", reason=f"{type(error).__name__}: {error}")
        save(path, payload)
        raise SystemExit(1)
    finally:
        signal.signal(signal.SIGTERM, previous)
    print(f"Saved {payload['selected_tasks_completed']}/{len(selected)} selected input metadata records; no model claim.")
    if not success:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
