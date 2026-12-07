"""Bounded eight-GPU Pool orchestration; dataset shards retain their own evidence.

Launch under an external ``timeout 14400`` in an approved NUMS Pool allocation.
This parent never imports Torch. Children use four disjoint CPU cores each and
one allocated GPU; a physical-RSS watchdog complements the external wall limit.
No dataset, failed shard or interrupted request is automatically retried.
Optional exact-only and oracle-only phases retain all51 coverage cells and
complete only the requested partial phase, never the full success criterion.
"""

import argparse
from collections import deque
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
from time import monotonic, sleep

from .execution import execution_identity, verify_source
from .workload import manifest

GPU_COUNT, CPUS_PER_WORKER = 8, 4
RSS_BYTES = 48 * 1024**3
MAX_WALL_SECONDS, MAX_DATASET_SECONDS = 14100, 3600
CHILD_MODULE = "tfm_toolkit.tools.interpretation.per_prediction_feature_attribution.tabarena_benchmark"


def save(path, payload):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def allocated_gpus(environ=None, query=None):
    """Resolve precisely eight whole GPUs, respecting CUDA visibility order."""
    environ = os.environ if environ is None else environ
    query = query or (lambda: subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"], text=True))
    visible = environ.get("CUDA_VISIBLE_DEVICES")
    devices = [value.strip() for value in visible.split(",")] if visible is not None else None
    if devices is None or any(device.isdecimal() for device in devices):
        inventory = [line.strip() for line in query().splitlines() if line.strip()]
        if devices is None:
            devices = inventory
        else:
            try:
                devices = [inventory[int(device)] if device.isdecimal() else device for device in devices]
            except IndexError as error:
                raise ValueError("CUDA_VISIBLE_DEVICES index is absent from the GPU inventory.") from error
    if (len(devices) != GPU_COUNT or len({device.lower() for device in devices}) != GPU_COUNT
            or any(not re.fullmatch(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", device) for device in devices)):
        raise ValueError("Pool orchestration requires exactly eight distinct allocated whole-GPU UUIDs.")
    return devices


def cpu_partitions(available=None):
    """Require Linux affinity support and four disjoint CPUs for every worker."""
    if available is None:
        if not hasattr(os, "sched_getaffinity") or not hasattr(os, "sched_setaffinity"):
            raise RuntimeError("Pool workers require Linux CPU affinity support.")
        available = os.sched_getaffinity(0)
    cpus = sorted(set(available))
    if len(cpus) < GPU_COUNT * CPUS_PER_WORKER:
        raise ValueError("Eight Pool workers require at least 32 allocated logical CPUs.")
    return [cpus[i * CPUS_PER_WORKER:(i + 1) * CPUS_PER_WORKER] for i in range(GPU_COUNT)]


def child_command(args, row, shard, cache):
    command = [sys.executable, "-m", CHILD_MODULE, "--backend", args.backend,
        "--dataset", row["dataset_name"], "--queries", str(args.queries),
        "--repeats", str(args.repeats), "--batch-size", str(args.batch_size),
        "--backend-options", args.backend_options, "--regression-options", args.regression_options,
        "--classification-options", args.classification_options, "--cache", str(cache),
        "--commit", args.commit, "--source-sha256", args.source_sha256,
        "--execution-target", "pool", "--execution-id", args.execution_id, "--output", str(shard)]
    if args.manifest:
        command.extend(["--manifest", args.manifest])
    if getattr(args, "oracle_only", False):
        command.append("--oracle-only")
    return command


def requested_phase(args):
    oracle_only, exact_only = (getattr(args, flag, False) for flag in ("oracle_only", "exact_only"))
    if oracle_only or exact_only:
        scope = "partial_requested_phase"
    else:
        scope = "all51_requested" if args.queries == 32 and args.repeats >= 20 else "pilot_all51_requested"
    return {"scope": scope, "phase": "oracle_collection" if oracle_only else "oracles_and_warm_timings",
            "oracle_only": oracle_only, "exact_only": exact_only,
            "dataset_selection": "exact18" if exact_only else "all51",
            "warm_timings_requested": not oracle_only}


def dataset_plan(args, rows, output):
    cells = []
    for row in rows:
        exact = int(row["num_features"]) <= 10
        selected = not getattr(args, "exact_only", False) or exact
        cells.append({"dataset": row["dataset_name"], "task_id": int(row["task_id_str"]),
            "backend": args.backend, "exact_audit": exact, "selected": selected,
            "status": "not_run" if selected else "not_selected",
            "shard": str(output / "shards" / f"{args.backend}-{row['task_id_str']}.json"),
            "log": str(output / "logs" / f"{args.backend}-{row['task_id_str']}.log")})
    return cells


# -S suppresses site initialization in this short-lived bootstrap. Only after
# affinity and signal masks are set does exec start the normal benchmark Python.
WORKER_BOOTSTRAP = """import json, os, signal, sys
os.sched_setaffinity(0, json.loads(sys.argv[1]))
signal.pthread_sigmask(signal.SIG_SETMASK, json.loads(sys.argv[2]))
os.execvpe(sys.argv[3], sys.argv[3:], os.environ)
"""


def worker_bootstrap(command, affinity, original_mask):
    """Configure a fresh interpreter, avoiding preexec hooks in a BLAS parent."""
    return [sys.executable, "-S", "-c", WORKER_BOOTSTRAP,
            json.dumps(list(affinity)), json.dumps(sorted(int(value) for value in original_mask)),
            *command]


def physical_rss(pid):
    """Sum RSS of this owned child tree; shared pages may be conservatively counted twice."""
    import psutil
    try:
        process = psutil.Process(pid)
        tree = [process] + process.children(recursive=True)
    except psutil.NoSuchProcess:
        return 0
    total = 0
    for process in tree:
        try:
            total += process.memory_info().rss
        except psutil.NoSuchProcess:
            pass
    return total


@dataclass
class Running:
    process: object
    log: object
    record: dict
    started: float
    owned_session: bool


def terminate_owned(running):
    """Signal only a process group created by this orchestrator's Popen call."""
    if not running.owned_session:
        raise ValueError("Refusing to signal a process without an owned-session receipt.")
    for signum in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(running.process.pid, signum)
        except ProcessLookupError:
            pass
        try:
            running.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
    if running.process.poll() is None:
        raise RuntimeError("Owned child did not terminate after SIGKILL.")


def result_status(record, returncode, queries, *, oracle_only=False):
    if returncode != 0:
        return "failed", f"Child exited with code {returncode}; inspect retained shard/log."
    try:
        payload = json.loads(Path(record["shard"]).read_text())
        if not isinstance(payload, dict):
            raise ValueError("Child result must be a JSON object.")
        if oracle_only and (payload.get("scope") != "oracle_collection"
                or not isinstance(payload.get("config"), dict)
                or payload["config"].get("oracle_only") is not True
                or payload.get("records") != []):
            raise ValueError("Oracle-only child must declare oracle collection and retain zero timed records.")
        if not oracle_only and payload.get("scope") == "oracle_collection":
            raise ValueError("Oracle collection cannot complete a requested timing phase.")
        active = [cell for cell in payload["coverage"] if cell["dataset"] == record["dataset"]]
        if len(active) != 1:
            raise ValueError("Expected one active dataset coverage cell.")
        cell = active[0]
        if cell["status"] == "completed" and cell["queries_completed"] == queries:
            return "completed", None
        return "failed_or_incomplete", cell.get("reason") or cell["status"]
    except (OSError, ValueError, KeyError, TypeError) as error:
        return "invalid_result", f"{type(error).__name__}: {error}"


def run(args, rows, gpus, cpus, output, payload):
    payload.update(requested_phase(args))
    for row in payload["datasets"]:
        row.setdefault("selected", row.get("status") != "not_selected" and
                       (not getattr(args, "exact_only", False) or row.get("exact_audit", False)))
        if not row["selected"]:
            row["status"] = "not_selected"
    selected = [row for row in payload["datasets"] if row["selected"]]
    pending = deque(sorted((row for row in selected if row["status"] == "not_run"),
                           key=lambda row: not row.get("exact_audit", False)))
    payload["execution_order"] = [row["dataset"] for row in pending]
    running = {}
    by_name = {row["dataset_name"]: row for row in rows}
    started, deadline = monotonic(), monotonic() + args.wall_seconds
    plan = output / "pool-plan.json"
    save(plan, payload)
    try:
        while pending or running:
            now = monotonic()
            if now >= deadline:
                for record in pending:
                    record.update(status="not_run_wall_limit", reason="Internal Pool wall limit reached.")
                pending.clear()
            for slot in range(GPU_COUNT):
                if slot in running or not pending or now >= deadline:
                    continue
                record = pending.popleft()
                row = by_name[record["dataset"]]
                shard, log_path = Path(record["shard"]), Path(record["log"])
                cache = Path(os.environ.get("TMPDIR", str(output / "cache"))) / f"attribution-openml-gpu-{slot}"
                command = child_command(args, row, shard, cache)
                environment = dict(os.environ, CUDA_VISIBLE_DEVICES=gpus[slot], OMP_NUM_THREADS="4",
                    MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4", NUMEXPR_NUM_THREADS="4",
                    TOKENIZERS_PARALLELISM="false")
                record.update(status="launching", gpu_uuid=gpus[slot], cpu_affinity=cpus[slot],
                              command=command, elapsed_seconds=0., peak_tree_rss_bytes=0)
                save(plan, payload)
                log = None
                # Defer interruption until the owned-session receipt is stored.
                # Restore the original mask in both the new child and parent.
                previous_mask = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT, signal.SIGTERM})
                try:
                    log = log_path.open("x")
                    launch_command = worker_bootstrap(command, cpus[slot], previous_mask)
                    record["launch_command"] = launch_command
                    process = subprocess.Popen(launch_command, env=environment, stdout=log,
                        stderr=subprocess.STDOUT, start_new_session=True)
                    running[slot] = Running(process, log, record, monotonic(), True)
                    record.update(status="running", pid=process.pid, owned_session=True)
                except Exception as error:
                    if log is not None:
                        log.close()
                    record.update(status="failed_launch", reason=f"{type(error).__name__}: {error}")
                finally:
                    signal.pthread_sigmask(signal.SIG_SETMASK, previous_mask)
                save(plan, payload)
            for slot, child in list(running.items()):
                record = child.record
                record["elapsed_seconds"] = monotonic() - child.started
                record["peak_tree_rss_bytes"] = max(record["peak_tree_rss_bytes"], physical_rss(child.process.pid))
                returncode = child.process.poll()
                reason = ("wall_limit" if monotonic() >= deadline else
                          "dataset_timeout" if record["elapsed_seconds"] >= args.dataset_timeout_seconds else
                          "rss_limit" if record["peak_tree_rss_bytes"] > RSS_BYTES else None)
                if returncode is None and reason:
                    terminate_owned(child)
                    record.update(status=reason, reason="Owned child terminated at the recorded resource bound.")
                elif returncode is not None:
                    status, failure = result_status(record, returncode, args.queries, oracle_only=getattr(args, "oracle_only", False))
                    record.update(status=status, reason=failure)
                else:
                    continue
                record["returncode"] = child.process.poll()
                child.log.close()
                del running[slot]
                save(plan, payload)
            payload["elapsed_seconds"] = monotonic() - started
            save(plan, payload)
            if pending or running:
                sleep(1)
    finally:
        # KeyboardInterrupt, parent SIGTERM handler, and unexpected failures
        # cannot leave this chat's model processes running without supervision.
        cleanup_errors = []
        for child in running.values():
            try:
                terminate_owned(child)
                child.record.update(status="parent_interrupted", returncode=child.process.poll())
            except Exception as error:
                cleanup_errors.append(f"pid={child.process.pid}: {type(error).__name__}: {error}")
                child.record.update(status="cleanup_failed", reason=cleanup_errors[-1])
            finally:
                child.log.close()
        for record in pending:
            record.update(status="not_run_parent_interrupted")
        payload["elapsed_seconds"] = monotonic() - started
        success_status = ("complete_requested_phase" if getattr(args, "oracle_only", False)
                          or getattr(args, "exact_only", False) else "completed")
        payload["status"] = success_status if selected and all(r["status"] == "completed" for r in selected) else "incomplete"
        if cleanup_errors:
            payload["cleanup_errors"] = cleanup_errors
        save(plan, payload)
        if cleanup_errors:
            raise RuntimeError("Owned child cleanup failed; inspect retained cleanup_errors.")
    return payload["status"] in ("completed", "complete_requested_phase")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", required=True, choices=("causilo", "kumo", "tabpfn"))
    for option in ("backend-options", "regression-options", "classification-options"):
        parser.add_argument("--" + option, default="{}")
    parser.add_argument("--manifest")
    parser.add_argument("--oracle-only", action="store_true", help="Collect games/references without warm timings")
    parser.add_argument("--exact-only", action="store_true", help="Select the 18 exact-audit datasets; retain all51 coverage cells")
    parser.add_argument("--queries", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--wall-seconds", type=int, default=MAX_WALL_SECONDS)
    parser.add_argument("--dataset-timeout-seconds", type=int, default=MAX_DATASET_SECONDS)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--source-sha256", required=True)
    parser.add_argument("--execution-id", required=True)
    parser.add_argument("--output-directory", required=True)
    args = parser.parse_args()
    if (not 1 <= args.queries <= 32 or args.repeats < 1 or args.batch_size < 1
            or not 1 <= args.wall_seconds <= MAX_WALL_SECONDS
            or not 1 <= args.dataset_timeout_seconds <= MAX_DATASET_SECONDS):
        parser.error("Require queries1..32, positive repeats/batch, wall<=14100s, dataset<=3600s.")
    try:
        if not all(isinstance(json.loads(value), dict) for value in
                   (args.backend_options, args.regression_options, args.classification_options)):
            raise ValueError("Expected JSON objects")
    except ValueError as error:
        parser.error(f"Backend options must be JSON objects: {error}")
    source, identity = verify_source(args.commit, args.source_sha256), execution_identity("pool", args.execution_id)
    gpus, cpus, rows = allocated_gpus(), cpu_partitions(), manifest(args.manifest)
    output = Path(args.output_directory).resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / "shards").mkdir()
    (output / "logs").mkdir()
    payload = {**requested_phase(args),
        "acceptance": "not_assessed; full benchmark report and manual audit required", "source": source,
        **identity, "config": vars(args), "status": "running", "resources": {
            "gpu_uuids": gpus, "cpu_affinity": cpus, "cpus_per_worker": CPUS_PER_WORKER,
            "physical_rss_watchdog_bytes_per_child_tree": RSS_BYTES, "watchdog_poll_seconds": 1,
            "external_timeout_required_seconds": 14400},
        "datasets": dataset_plan(args, rows, output)}
    def interrupted(signum, frame):
        raise KeyboardInterrupt("Pool parent received SIGTERM")
    old_handler = signal.signal(signal.SIGTERM, interrupted)
    try:
        success = run(args, rows, gpus, cpus, output, payload)
    finally:
        signal.signal(signal.SIGTERM, old_handler)
    print(f"Saved {len(rows)} dataset orchestration receipts; status={payload['status']}; no acceptance claim.")
    if not success:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
