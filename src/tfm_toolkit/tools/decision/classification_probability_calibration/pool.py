"""Prepare and supervise an eight-GPU, whole-dataset Core2K capture queue.

Prepared orchestration, not evidence of an executed sweep. No provider setup,
downloads or submission occurs here. Supply a JSON config containing the
official_splits, metadata, metadata_sha256, metadata_revision, asset_root,
source_commit and backends. Each of the three backend entries supplies factory,
model_options, provenance and python paths (prepared, pinned runtimes).

``plan --config CONFIG --output PLAN`` freezes 294 backend/dataset tasks using
only metadata row/feature counts. ``run --config CONFIG --plan PLAN --output DIR``
uses eight workers, four pinned CPUs each, and one child process per GPU. The
Linux Pool allocation must provide at least 32 CPUs and 256 GiB RAM; NUMS picks
its CPU/RAM profile, not this module. The shell launcher bounds the entire
invocation to eight hours. Stop launching 15 minutes before that bound. A signal
terminates only this dispatcher's process groups and writes interrupted/missing
receipts. Each dataset owns capture/BACKEND/DATASET/attempt-0001; existing failed
split records are never selectively replaced. Re-run an identical output to
continue missing splits, or choose a NEW output for a separately recorded retry.

For NUMS continuation, copy the immutable prior result tree into a new writable
output first, preserving bytes and all prior receipts. Do not write a mounted
read-only predecessor in place. Retain parent Request ID and input-tree hash in
the caller's continuation receipt. This module never invents those bindings.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import time

from .benchmark import BACKENDS, PINNED_SPLIT_SHA256, _strict_json, read_official_manifest
from .core2k import freeze_config
from .provenance import stable_provenance
from .source import file_hash, load_metadata

WORKERS, CPUS_PER_WORKER = 8, 4
ENVELOPE_SECONDS, DRAIN_SECONDS = 8 * 3600, 15 * 60
MIN_MEMORY_BYTES = 256 * 1024**3
MODULE = "tfm_toolkit.tools.decision.classification_probability_calibration.core2k"


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def load_config(path):
    config = json.loads(Path(path).read_text())
    required = {"official_splits", "metadata", "metadata_sha256", "metadata_revision",
                "asset_root", "source_commit", "backends"}
    if not required.issubset(config):
        raise ValueError(f"Missing configuration keys: {sorted(required - set(config))}")
    if set(config["backends"]) != set(BACKENDS):
        raise ValueError("Pool capture needs exactly causilo, kumo and tabpfn configs.")
    if config.get("seed", 19) != 19:
        raise ValueError("This frozen Pool protocol uses seed 19.")
    if not isinstance(config["source_commit"], str) or not re.fullmatch(r"[0-9a-f]{40}", config["source_commit"]):
        raise ValueError("source_commit must be the submitted full Git SHA.")
    for backend, entry in config["backends"].items():
        for key in ("factory", "model_options", "provenance", "python"):
            if not isinstance(entry.get(key), str) or not entry[key]:
                raise ValueError(f"{backend} needs an explicit {key}.")
    return config


def make_tasks(expected, metadata):
    """Whole-dataset tasks; cost ordering never inspects labels or scores."""
    by_dataset = {}
    for dataset, split in expected:
        by_dataset.setdefault(dataset, []).append(split)
    tasks = []
    for dataset, splits in sorted(by_dataset.items()):
        if not dataset or dataset in (".", "..") or "/" in dataset or "\\" in dataset:
            raise ValueError("Dataset names must be safe single directory components.")
        row = metadata[dataset]
        # These published metadata names are optional cost hints, never gates.
        # Missing hints get the same positive default and deterministic ties.
        def positive(names):
            for name in names:
                try:
                    value = int(row.get(name, ""))
                except (TypeError, ValueError):
                    continue
                if value > 0:
                    return value
            return 1
        cost = len(splits) * positive(("num_instances", "num_rows", "n_rows")) * positive(
            ("num_features", "n_features"))
        for backend in BACKENDS:
            tasks.append({"backend": backend, "dataset": dataset,
                          "splits": sorted(splits), "metadata_cost": cost})
    return sorted(tasks, key=lambda task: (-task["metadata_cost"], task["dataset"], task["backend"]))


def prepare_plan(config):
    expected = read_official_manifest(config["official_splits"])
    metadata = load_metadata(config["metadata"], config["metadata_sha256"])
    tasks = make_tasks(expected, metadata)
    if len(tasks) != 294 or sum(len(t["splits"]) for t in tasks) != 4338:
        raise ValueError("The Pool plan must cover 98 datasets / 1446 splits for all three backends.")
    configs = {}
    for backend, entry in config["backends"].items():
        configs[backend] = {"factory": entry["factory"], "python": entry["python"],
                            "model_options_sha256": file_hash(entry["model_options"]),
                            "stable_provenance_sha256": digest(stable_provenance(
                                _strict_json(Path(entry["provenance"]).read_bytes())))}
    return {"schema_version": 1, "prepared_only": True, "source_commit": config["source_commit"],
            "official_sha256": PINNED_SPLIT_SHA256, "metadata_sha256": config["metadata_sha256"],
            "metadata_revision": config["metadata_revision"], "seed": 19,
            "workers": WORKERS, "cpus_per_worker": CPUS_PER_WORKER,
            "minimum_allocation_memory_bytes": MIN_MEMORY_BYTES,
            "envelope_seconds": ENVELOPE_SECONDS, "drain_seconds": DRAIN_SECONDS,
            "backends": configs, "tasks": tasks}


def task_key(task):
    return task["backend"] + "/" + task["dataset"]


def capture_command(config, task, output, remaining):
    entry = config["backends"][task["backend"]]
    args = [entry["python"], "-u", "-m", MODULE]
    for key in ("asset_root", "official_splits", "metadata", "metadata_sha256", "metadata_revision"):
        args += ["--" + key.replace("_", "-"), str(config[key])]
    for key in ("factory", "model_options", "provenance"):
        args += ["--" + key.replace("_", "-"), entry[key]]
    return args + ["--source-commit", config["source_commit"], "--seed", "19",
                   "--cpus", str(CPUS_PER_WORKER), "--backend", task["backend"],
                   "--dataset", task["dataset"], "--output", str(output),
                   "--time-budget-seconds", str(max(1, int(remaining)))]


def task_coverage(output, task):
    """Read only the lightweight index; replay verifies every content hash."""
    path = Path(output) / "record-index.json"
    if not path.exists():
        return {"attempted": 0, "expected": len(task["splits"]), "complete": False}
    index = json.loads(path.read_text())
    expected = {(task["backend"], task["dataset"], split) for split in task["splits"]}
    keys = [tuple(entry[k] for k in ("backend", "dataset", "split_id")) for entry in index["records"]]
    if len(keys) != len(set(keys)) or not set(keys).issubset(expected):
        raise ValueError("Task capture index contains duplicate or unexpected identities.")
    return {"attempted": len(keys), "expected": len(expected), "complete": set(keys) == expected,
            "index_sha256": file_hash(path)}


def child_environment(device, cpus):
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(device)
    # Do not pass the whole-node count as this child's private CPU budget.
    env["SLURM_CPUS_PER_TASK"] = str(len(cpus))
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "ARROW_NUM_THREADS"):
        env[key] = str(len(cpus))
    return env


def _kill_group(child, sig):
    if child.poll() is None:
        try:
            os.killpg(child.pid, sig)
        except ProcessLookupError:
            pass


def supervise(tasks, command, root, devices, cpu_sets, *, seconds=ENVELOPE_SECONDS,
              drain=DRAIN_SECONDS, clock=time.monotonic, sleep=time.sleep):
    """Single coordinator: at most one child per device; no shared capture roots.

    ``command(task, capture_path, seconds_remaining)`` is injected for tiny tests.
    The dispatcher holds an exclusive directory lease. Signal handlers merely
    request a stop; terminal receipts are written after child processes exit.
    """
    root = Path(root)
    if (not tasks or not devices or len(devices) > WORKERS or len(devices) != len(cpu_sets)
            or len(set(devices)) != len(devices) or seconds <= drain or drain < 0):
        raise ValueError("Need distinct devices/CPU sets and a positive launch window.")
    assigned = [cpu for rows in cpu_sets for cpu in rows]
    if not all(cpu_sets) or len(assigned) != len(set(assigned)):
        raise ValueError("Worker CPU affinities must be nonempty and disjoint.")
    root.mkdir(parents=True, exist_ok=True)
    lease = root / ".dispatcher-active"
    lease.mkdir()  # Never infer that an old lease means a live process is dead.
    atomic_json(lease / "owner.json", {"pid": os.getpid(), "request_id": os.environ.get("NUMS_REQUEST_ID")})
    queue = list(tasks)
    started, active, receipts = clock(), {}, {}
    interrupted = False
    stopped_at = None
    previous = {}
    def event(receipt):
        print(json.dumps({"event": "pool_task_terminal", "task": task_key(receipt["task"]),
                          "state": receipt["state"], "coverage": receipt.get("coverage"),
                          "elapsed_seconds": clock()-started}, allow_nan=False), flush=True)
    def report(error=None):
        value = {"elapsed_seconds": clock()-started, "interrupted": interrupted,
                 "tasks_requested": len(tasks), "states": dict(Counter(r["state"] for r in receipts.values())),
                 "missing_tasks": [task_key(t) for t in tasks if task_key(t) not in receipts],
                 "incomplete_tasks": [key for key, r in receipts.items() if r["state"] != "attempted"],
                 "full_attempted_coverage": len(receipts) == len(tasks) and
                                           all(r["state"] == "attempted" for r in receipts.values())}
        if error is not None:
            value["error"] = error
        atomic_json(root / "dispatch-report.json", value)
        return value
    def stop(signum, frame):
        nonlocal interrupted
        interrupted = True
    for sig in (signal.SIGTERM, signal.SIGINT):
        previous[sig] = signal.signal(sig, stop)
    try:
        while queue or active:
            elapsed = clock() - started
            hard_stop = interrupted or elapsed >= seconds
            if hard_stop and stopped_at is None:
                stopped_at = clock()
                for child, *_ in active.values():
                    _kill_group(child, signal.SIGTERM)
            if stopped_at is not None and clock() - stopped_at >= 10:
                for child, *_ in active.values():
                    _kill_group(child, signal.SIGKILL)
            if not hard_stop and elapsed < seconds - drain:
                for worker, device in enumerate(devices):
                    if worker in active or not queue:
                        continue
                    task = queue.pop(0)
                    output = root / "capture" / task["backend"] / task["dataset"] / "attempt-0001"
                    log_path = root / "logs" / (task_key(task).replace("/", "--") + ".log")
                    log_path.parent.mkdir(exist_ok=True)
                    log = log_path.open("ab")
                    cpus = cpu_sets[worker]
                    def affinity(rows=cpus):
                        os.sched_setaffinity(0, rows)
                    argv = command(task, output, seconds-drain-elapsed)
                    receipt_path = root / "receipts" / (task_key(task).replace("/", "--") + ".json")
                    receipt = {"task": task, "worker": worker, "gpu": str(device),
                               "cpus": list(cpus), "command": argv, "state": "launching",
                               "request_id": os.environ.get("NUMS_REQUEST_ID"),
                               "capture_path": output.relative_to(root).as_posix()}
                    if receipt_path.exists():
                        receipt["previous"] = json.loads(receipt_path.read_text())
                    atomic_json(receipt_path, receipt)
                    try:
                        child = subprocess.Popen(argv, env=child_environment(device, cpus),
                            stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                            preexec_fn=affinity if hasattr(os, "sched_setaffinity") else None)
                    except (OSError, subprocess.SubprocessError) as error:
                        log.close()
                        receipt.update(state="launch_failed", reason=f"{type(error).__name__}: {error}")
                        atomic_json(receipt_path, receipt)
                        receipts[task_key(task)] = receipt
                        event(receipt)
                        continue
                    receipt.update(pid=child.pid, state="running")
                    atomic_json(receipt_path, receipt)
                    active[worker] = child, log, receipt_path, receipt, output
            for worker, (child, log, receipt_path, receipt, output) in list(active.items()):
                code = child.poll()
                if code is None:
                    continue
                log.close()
                coverage = task_coverage(output, receipt["task"])
                receipt.update(exit_code=code, coverage=coverage,
                               state="interrupted" if stopped_at is not None else
                                     "attempted" if code == 0 and coverage["complete"] else "incomplete")
                atomic_json(receipt_path, receipt)
                receipts[task_key(receipt["task"])] = receipt
                event(receipt)
                del active[worker]
            if not active and (hard_stop or clock()-started >= seconds-drain):
                break
            if active:
                sleep(.1)
        return report()
    except Exception as error:
        for child, log, receipt_path, receipt, output in active.values():
            _kill_group(child, signal.SIGKILL)
            child.wait()
            log.close()
            receipt.update(state="interrupted", exit_code=child.returncode,
                           reason=f"Dispatcher error: {type(error).__name__}: {error}")
            atomic_json(receipt_path, receipt)
            receipts[task_key(receipt["task"])] = receipt
            event(receipt)
        active.clear()
        report(f"{type(error).__name__}: {error}")
        raise
    finally:
        for child, log, *_ in active.values():
            _kill_group(child, signal.SIGKILL)
            child.wait()
            log.close()
        for sig, handler in previous.items():
            signal.signal(sig, handler)
        (lease / "owner.json").unlink()
        lease.rmdir()


def allocation():
    if not hasattr(os, "sched_getaffinity"):
        raise ValueError("Pool dispatcher requires a Linux CPU allocation.")
    cpus = sorted(os.sched_getaffinity(0))
    if len(cpus) < WORKERS * CPUS_PER_WORKER:
        raise ValueError("Allocation must supply at least 32 CPUs for eight bounded workers.")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible:
        devices = visible.split(",")
    else:
        devices = subprocess.check_output(["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"],
                                          text=True).strip().splitlines()
    if len(devices) != WORKERS or len(set(devices)) != WORKERS:
        raise ValueError("Expected exactly eight allocated visible GPUs.")
    # Observe the allocation profile instead of pretending NUMS accepts RAM flags.
    limit_path = Path("/sys/fs/cgroup/memory.max")
    limit = limit_path.read_text().strip() if limit_path.exists() else "max"
    available = int(limit) if limit != "max" else int(next(
        line.split()[1] for line in Path("/proc/meminfo").read_text().splitlines()
        if line.startswith("MemTotal:"))) * 1024
    if available < MIN_MEMORY_BYTES:
        raise ValueError("Measured allocation memory profile is below the frozen 256 GiB floor.")
    return devices, [cpus[i*CPUS_PER_WORKER:(i+1)*CPUS_PER_WORKER] for i in range(WORKERS)], available


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "run"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=ENVELOPE_SECONDS,
                        help="Remaining whole-job budget after bootstrap, at most 28800 seconds")
    args = parser.parse_args()
    if not DRAIN_SECONDS < args.seconds <= ENVELOPE_SECONDS:
        parser.error("--seconds must be greater than 900 and at most 28800")
    config = load_config(args.config)
    plan = prepare_plan(config)
    if args.action == "plan":
        atomic_json(args.output, plan)
        return
    if args.plan is None or json.loads(args.plan.read_text()) != plan:
        parser.error("Run requires the unchanged frozen --plan.")
    devices, cpus, memory = allocation()
    args.output.mkdir(parents=True, exist_ok=True)
    freeze_config(args.output / "pool-plan.json", plan)
    report = supervise(plan["tasks"], lambda task, out, left: capture_command(config, task, out, left),
                       args.output, devices, cpus, seconds=args.seconds)
    report.update(plan_sha256=digest(plan), allocation_memory_bytes=memory)
    atomic_json(args.output / "dispatch-report.json", report)
    print(json.dumps(report))
    if not report["full_attempted_coverage"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
