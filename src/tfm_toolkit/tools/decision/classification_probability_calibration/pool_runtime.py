"""Prepare pinned private runtimes, verify three pilots, then capture Core2K.

Run pool_runtime.sh only inside the approved eight-GPU NUMS Pool allocation.
No submission occurs here. The registered tabular-eval-runtime:v1 image supplies
the base Python/torch stack; SDKs and hash-locked TabPFN settings dependencies
install into one private overlay. External prepared backend modules and their
lock remain runtime dependencies in results/runtime, never shared source edits.

Stable paths under --output allow a byte-preserved prior result tree to resume
at the same in-container location. Keep the submitted source revision, model
pins, registered runtime, hardware profile and config fixed across continuations.
Retain prior receipts and use --parent-request-id/--input-tree-sha256 to bind a
copied continuation tree. Each request repeats fresh official churn/r0f0 pilots
for all backends before dispatching the 294-task metadata-only full plan. Reserve
the final two hours of the original eight-hour allocation for three CPU-only
saved-probability replays after GPU children finish. This same-request sequence
keeps private retained data usable without publishing or remounting an asset.

All artifacts are private research outputs. TabPFN's approved original v3.5
weights have separate noncommercial-research terms; Kumo weights use OpenMDW-1.1.
This bootstrap neither publishes predictions nor changes those permissions.
"""
from __future__ import annotations

import argparse
import codecs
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

from .benchmark import PINNED_REVISION, PINNED_SPLIT_SHA256
from .kumo_studio_smoke import (
    SDK_URL as KUMO_SDK_URL, SDK_SHA256 as KUMO_SDK_SHA256,
    PROVIDER_URL as KUMO_PROVIDER_URL, PROVIDER_COMMIT as KUMO_PROVIDER_COMMIT,
    PROVIDER_SHA256 as KUMO_PROVIDER_SHA256,
    CHECKPOINT_URL as KUMO_CHECKPOINT_URL, CHECKPOINT_REVISION as KUMO_CHECKPOINT_REVISION,
    CHECKPOINT_SHA256 as KUMO_CHECKPOINT_SHA256, download,
)
from .provenance import job_identity, stable_provenance
from .source import file_hash, resolve_source_commit
from .studio_smoke import METADATA_REVISION, METADATA_SHA256

BASE = "tfm_toolkit.tools.decision.classification_probability_calibration."
BACKENDS = ("causilo", "kumo", "tabpfn")
IMAGE = "tabular-eval-runtime:v1"
WORKERS, CPUS = 8, 4
ENVELOPE_SECONDS, DRAIN_SECONDS, FINALIZE_SECONDS = 8 * 3600, 900, 60
CPU_REPLAY_RESERVE_SECONDS = 2 * 3600
TERMINATION_GRACE_SECONDS, KILL_WAIT_SECONDS, OUTPUT_DRAIN_SECONDS = 20, 2, 3
CLEANUP_RESERVE_SECONDS = TERMINATION_GRACE_SECONDS + 2*KILL_WAIT_SECONDS + OUTPUT_DRAIN_SECONDS
CAUSILO_SDK_URL = "https://files.pythonhosted.org/packages/88/a1/c9c9ff9f90b7f49ee63529572054eef6ef7d5d76b757eb181ebb628d1d70/causilo-1.5.1-py3-none-any.whl"
CAUSILO_SDK_SHA256 = "9d4c82528162404d77612ea5fde71978417ae708e1c278e2723ae499d7f27e77"
CAUSILO_CHECKPOINT_REVISION = "4ca2275bae85014a19422e8c18fcf8f24c5c14e1"
CAUSILO_CHECKPOINT_SHA256 = "b378d856b0d4cf894426b5d2023db186c44b5e0d1b9261046ccb1f433bc99bf2"
CAUSILO_ASSET_ROOT = Path("/inputs/causilo-weights/data")
TABPFN_SDK_URL = "https://files.pythonhosted.org/packages/d3/3e/0d9aa989798922c8a37ab718015940928042c9d59adc6f1f5afbd7c7c51a/tabpfn-10.3.0-py3-none-any.whl"
TABPFN_SDK_SHA256 = "dc49b759919214c3db55dfc4c4f6b13b475bbff7a45f52f3003eae4054fcef22"
TABPFN_PROVIDER_COMMIT = "f6e2d9671f75ccca50585b53e78d6ab94b6f8882"
TABPFN_PROVIDER_URL = f"https://raw.githubusercontent.com/nums-ai/tfm-toolkit/{TABPFN_PROVIDER_COMMIT}/src/tfm_toolkit/backends/tabpfn.py"
TABPFN_PROVIDER_SHA256 = "2e1dbdfb3f6f2c091e7a36bf8034b3f8d21f62d4c8cc87cf159d6b193b1cfc48"
TABPFN_LOCK_COMMIT = "6350f5898357a8a11127cc8bd464f799b9848a32"
TABPFN_LOCK_URL = f"https://raw.githubusercontent.com/nums-ai/tfm-toolkit/{TABPFN_LOCK_COMMIT}/src/tfm_toolkit/tools/context/per_query_context_selection/tabpfn-overlay.lock"
TABPFN_LOCK_SHA256 = "3029a8a615504b5712681a72d82f48c72d5eafa9c736386affbd328e3ecf4882"
TABPFN_CHECKPOINT_REVISION = "06bf2ba35c80a92a3b9abb436b99cf49e7a0365e"
TABPFN_CHECKPOINT_FILENAME = "tabpfn-v3.5-20260909.safetensors"
TABPFN_CHECKPOINT_SHA256 = "ece4d67eadfea42eb0e610df5189bea60cb7f31073d81e9c7a019b76eacf0be3"
TABPFN_CHECKPOINT_URL = f"https://huggingface.co/Prior-Labs/tabpfn_3_5/resolve/{TABPFN_CHECKPOINT_REVISION}/{TABPFN_CHECKPOINT_FILENAME}"
FACTORIES = {"causilo": "causilo:CausiloClassifier", "kumo": "calibration_external_kumo:Kumo",
             "tabpfn": "calibration_external_tabpfn:TabPFN"}


def progress(event, **fields):
    print(json.dumps({"event": event, **fields}, allow_nan=False, separators=(",", ":")), flush=True)


def run_logged(command, log_path, *, cwd, env, timeout, output=None,
               term_grace=TERMINATION_GRACE_SECONDS, stop_event=None):
    """Live tee an owned process while the parent independently enforces time.

    The reader cannot extend the work deadline by waiting for a quiet pipe.
    A new session isolates termination from other jobs. On interruption give the
    dispatcher 20 seconds by default to terminate its own worker groups/lease;
    only this process's group receives TERM/KILL. Short grace values are useful
    for bounded CPU replay workers or tiny correctness fixtures. An optional
    stop_event requests the same owned-group cleanup, even for a quiet child.
    """
    if timeout <= 0 or term_grace < 0:
        raise ValueError("Owned process needs a positive work timeout and nonnegative grace.")
    if stop_event is not None and stop_event.is_set():
        raise RuntimeError("Owned process stop requested before launch.")
    output = sys.stdout if output is None else output
    log = Path(log_path).open("xb")
    process, reader = None, None
    errors = []
    previous_signals = {}

    def interrupted(signum, frame):
        raise RuntimeError(f"Pool phase interrupted by {signal.Signals(signum).name}.")

    def signal_owned(sig):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            pass

    def stop_owned():
        signal_owned(signal.SIGTERM)
        try:
            process.wait(timeout=term_grace)
        except subprocess.TimeoutExpired:
            signal_owned(signal.SIGKILL)
            process.wait(timeout=KILL_WAIT_SECONDS)
        if reader is not None and reader.ident is not None:
            reader.join(timeout=OUTPUT_DRAIN_SECONDS)
            if reader.is_alive():
                # A surviving descendant may still hold the inherited pipe.
                signal_owned(signal.SIGKILL)
                reader.join(timeout=KILL_WAIT_SECONDS)
                if reader.is_alive():
                    raise RuntimeError("Owned output reader did not drain after bounded group termination.")

    try:
        if threading.current_thread() is threading.main_thread():
            for sig in (signal.SIGTERM, signal.SIGINT):
                previous_signals[sig] = signal.signal(sig, interrupted)
        deadline = time.monotonic() + timeout
        process = subprocess.Popen(command, cwd=cwd, env=env, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, bufsize=0, start_new_session=True)

        def tee():
            decoder = codecs.getincrementaldecoder("utf-8")("replace")
            try:
                with log, process.stdout:
                    while True:
                        block = process.stdout.read(65536)
                        if not block:
                            break
                        log.write(block)
                        log.flush()
                        output.write(decoder.decode(block))
                        output.flush()
                    trailing = decoder.decode(b"", final=True)
                    if trailing:
                        output.write(trailing)
                        output.flush()
            except BaseException as error:
                errors.append(error)

        reader = threading.Thread(target=tee, name="calibration-owned-output", daemon=True)
        reader.start()
        while True:
            if stop_event is not None and stop_event.is_set():
                raise RuntimeError("Owned process stop requested.")
            if errors:
                raise RuntimeError(f"Owned process output tee failed: {errors[0]}") from errors[0]
            left = deadline - time.monotonic()
            if left <= 0:
                raise subprocess.TimeoutExpired(command, timeout)
            try:
                code = process.wait(timeout=min(.25, left))
                break
            except subprocess.TimeoutExpired:
                continue
        reader.join(timeout=OUTPUT_DRAIN_SECONDS)
        if reader.is_alive():
            raise RuntimeError("Owned process exited without closing its output stream.")
        if errors:
            raise RuntimeError(f"Owned process output tee failed: {errors[0]}") from errors[0]
        return code
    except BaseException as error:
        if process is not None:
            try:
                stop_owned()
            except Exception as cleanup_error:
                raise RuntimeError(f"Owned process cleanup failed after {type(error).__name__}: {error}; {cleanup_error}") from error
        else:
            log.close()
        raise
    finally:
        if reader is None or reader.ident is None:
            log.close()
            if process is not None and process.stdout is not None:
                process.stdout.close()
        for sig, previous in previous_signals.items():
            signal.signal(sig, previous)


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def write_config(path, value, *, runtime_identity=False):
    """Permit new request identity only; never overwrite a different protocol."""
    path = Path(path)
    if path.exists():
        previous = json.loads(path.read_text())
        old = stable_provenance(previous) if runtime_identity else previous
        new = stable_provenance(value) if runtime_identity else value
        if old != new:
            raise ValueError(f"Frozen runtime/model config differs: {path}; use a new result tree.")
        if previous == value:
            return
    atomic_json(path, value)


def artifact_specs(output):
    runtime = output / "runtime"
    # Models are deliberately downloaded only after the combined SDK import probe.
    return {
        "causilo_sdk": (CAUSILO_SDK_URL, runtime/"wheels/causilo-1.5.1-py3-none-any.whl", CAUSILO_SDK_SHA256, 20*1024**2),
        "kumo_sdk": (KUMO_SDK_URL, runtime/"wheels/structured_data_models-0.3.0-py3-none-any.whl", KUMO_SDK_SHA256, 20*1024**2),
        "tabpfn_sdk": (TABPFN_SDK_URL, runtime/"wheels/tabpfn-10.3.0-py3-none-any.whl", TABPFN_SDK_SHA256, 20*1024**2),
        "kumo_provider": (KUMO_PROVIDER_URL, runtime/"provider-source/calibration_external_kumo.py", KUMO_PROVIDER_SHA256, 1024**2),
        "tabpfn_provider": (TABPFN_PROVIDER_URL, runtime/"provider-source/calibration_external_tabpfn.py", TABPFN_PROVIDER_SHA256, 1024**2),
        "tabpfn_lock": (TABPFN_LOCK_URL, runtime/"locks/tabpfn-overlay.lock", TABPFN_LOCK_SHA256, 1024**2),
        "metadata": ("https://raw.githubusercontent.com/autogluon/tabarena/"+METADATA_REVISION+
                     "/packages/tabarena/src/tabarena/benchmark/task/metadata/sources/data/BeyondArena_tasks_metadata.csv",
                     output/"assets/BeyondArena_tasks_metadata.csv", METADATA_SHA256, 20*1024**2),
        "official_splits": (f"https://huggingface.co/nums-ai/causilo-1.5/resolve/{PINNED_REVISION}/benchmarks/beyondarena/split-results.csv",
                            output/"assets/split-results.csv", PINNED_SPLIT_SHA256, 20*1024**2),
        "kumo_checkpoint": (KUMO_CHECKPOINT_URL, runtime/"checkpoints/kumo/classifier.pt", KUMO_CHECKPOINT_SHA256, 120*1024**2),
        "tabpfn_checkpoint": (TABPFN_CHECKPOINT_URL, runtime/"checkpoints/tabpfn"/TABPFN_CHECKPOINT_FILENAME,
                              TABPFN_CHECKPOINT_SHA256, 900*1024**2),
    }


def sdk_requirements(specs):
    return "\n".join(f"{name} @ {specs[key][1].as_uri()} --hash=sha256:{specs[key][2]}"
                     for name, key in (("causilo", "causilo_sdk"), ("structured-data-models", "kumo_sdk"),
                                       ("tabpfn", "tabpfn_sdk"))) + "\n"


def install_commands(python, output):
    runtime = output / "runtime"
    common = ["/usr/local/bin/uv", "pip", "install", "--python", python, "--target", str(runtime/"site-packages"),
              "--no-deps", "--require-hashes", "--reinstall", "--only-binary", ":all:"]
    return [*common, "--offline", "-r", str(runtime/"locks/sdk-requirements.txt")], \
           [*common, "-r", str(runtime/"locks/tabpfn-overlay.lock")]


def runtime_environment(workspace, output, request_id, inherited=None):
    result = dict(os.environ if inherited is None else inherited)
    runtime = output/"runtime"
    result.update(PYTHONPATH=os.pathsep.join(map(str, (runtime/"site-packages", runtime/"provider-source", workspace/"src"))),
                  HF_HOME=str(runtime/"hf"), HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1",
                  UV_CACHE_DIR=str(runtime/"uv-cache"), XDG_CACHE_HOME=str(runtime/"cache"),
                  TABPFN_DISABLE_TELEMETRY="1", NUMS_REQUEST_ID=request_id)
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "ARROW_NUM_THREADS"):
        result[name] = str(CPUS)
    return result


def backend_specs(output, causilo_checkpoint):
    artifacts = artifact_specs(output)
    return {
        "causilo": {"factory": "causilo:CausiloClassifier", "wheel_sha256": CAUSILO_SDK_SHA256,
            "model_version": "causilo==1.5.1", "checkpoint_revision": CAUSILO_CHECKPOINT_REVISION,
            "checkpoint_sha256": CAUSILO_CHECKPOINT_SHA256,
            "execution_mode": "local light; one estimator; seed 19; use_kv_cache=False",
            "options": {"mode": "light", "n_estimators": 1, "device": "cuda", "random_state": 19,
                        "checkpoint_path": str(causilo_checkpoint), "use_kv_cache": False}},
        "kumo": {"factory": "calibration_external_kumo:Kumo", "wheel_sha256": KUMO_SDK_SHA256,
            "model_version": "nvidia/Kumo-Tabular v1.0.1; structured-data-models==0.3.0",
            "checkpoint_revision": KUMO_CHECKPOINT_REVISION, "checkpoint_sha256": KUMO_CHECKPOINT_SHA256,
            "provider_source_commit": KUMO_PROVIDER_COMMIT, "provider_source_sha256": KUMO_PROVIDER_SHA256,
            "execution_mode": "local small cached fit; eight estimators; batch one; model seed 42; reuse_model=True",
            "options": {"task": "classification", "checkpoint_path": str(artifacts["kumo_checkpoint"][1]),
                        "size": "small", "device": "cuda", "seed": 42, "num_estimators": 8,
                        "estimator_batch_size": 1, "reuse_model": True}},
        "tabpfn": {"factory": "calibration_external_tabpfn:TabPFN", "wheel_sha256": TABPFN_SDK_SHA256,
            "model_version": "Prior-Labs TabPFN 3.5 original; tabpfn==10.3.0",
            "checkpoint_revision": TABPFN_CHECKPOINT_REVISION, "checkpoint_sha256": TABPFN_CHECKPOINT_SHA256,
            "provider_source_commit": TABPFN_PROVIDER_COMMIT, "provider_source_sha256": TABPFN_PROVIDER_SHA256,
            "execution_mode": "local original v3.5; eight fixed estimators; model seed 42; fit_with_cache; auto-scale disabled; one preprocessing job; limits enforced",
            "options": {"task": "classification", "checkpoint_path": str(artifacts["tabpfn_checkpoint"][1]),
                        "checkpoint_sha256": TABPFN_CHECKPOINT_SHA256, "device": "cuda", "random_state": 42,
                        "n_estimators": 8, "fit_mode": "fit_with_cache", "inference_precision": "auto", "reuse_model": True}},
    }


def pool_config(output, commit, python):
    return {"asset_root": "/inputs/beyondarena/data", "official_splits": str(output/"assets/split-results.csv"),
            "metadata": str(output/"assets/BeyondArena_tasks_metadata.csv"), "metadata_sha256": METADATA_SHA256,
            "metadata_revision": METADATA_REVISION, "source_commit": commit, "seed": 19,
            "backends": {backend: {"factory": factory, "python": python,
                "model_options": str(output/"configs"/(backend+"-options.json")),
                "provenance": str(output/"configs"/(backend+"-provenance.json"))}
                         for backend, factory in FACTORIES.items()}}


def smoke_commands(config, backend, root):
    entry = config["backends"][backend]
    common = [value for key in ("asset_root", "official_splits", "metadata", "metadata_sha256", "metadata_revision", "source_commit", "seed")
              for value in ("--"+key.replace("_", "-"), str(config[key]))]
    capture = [entry["python"], "-u", "-m", BASE+"core2k", *common, "--backend", backend,
               "--factory", entry["factory"], "--model-options", entry["model_options"],
               "--provenance", entry["provenance"], "--cpus", str(CPUS), "--dataset", "churn", "--max-splits", "1",
               "--output", str(root/"capture")]
    evaluate = [entry["python"], "-u", "-m", BASE+"benchmark", *common,
                "--capture-dir", str(root/"capture"), "--output", str(root/"evaluation")]
    return capture, evaluate


def dispatch_command(python, output, deadline, *, now=None):
    capture_deadline = deadline - CPU_REPLAY_RESERVE_SECONDS
    seconds = math.floor(capture_deadline - (time.monotonic() if now is None else now) - FINALIZE_SECONDS)
    if seconds <= DRAIN_SECONDS:
        return None
    return [python, "-u", "-m", BASE+"pool", "run", "--config", str(output/"pool-config.json"),
            "--plan", str(output/"task-plan.json"), "--output", str(output/"sweep"), "--seconds", str(seconds)]


def cpu_replay_command(python, output, commit, request_id, deadline, *, now=None):
    seconds = math.floor(deadline - (time.monotonic() if now is None else now) - FINALIZE_SECONDS)
    if seconds <= 0:
        return None
    return [python, "-u", "-m", BASE+"pool_cpu_replay", "--config", str(output/"pool-config.json"),
            "--sweep-root", str(output/"sweep"), "--output", str(output/"evaluation/requests"/request_id),
            "--source-commit", commit, "--request-id", request_id, "--seconds", str(seconds)]


def record_cpu_summary(receipt, path):
    """Bind actual CPU evidence to this request; capture alone proves no target."""
    path = Path(path)
    summary = json.loads(path.read_text())
    if (summary.get("schema_version") != 1 or summary.get("request_id") != receipt["request_id"]
            or summary.get("source_commit") != receipt["source_commit"]):
        raise ValueError("CPU combined summary does not bind to this source commit and request.")
    criterion = summary.get("criterion_status")
    replay_complete = summary.get("replay_complete")
    continuation = summary.get("continuation_required")
    if (criterion not in ("met", "not_met", "unverified")
            or type(replay_complete) is not bool or type(continuation) is not bool
            or set(summary.get("backends", {})) != set(BACKENDS)
            or (criterion in ("met", "not_met") and (not replay_complete or continuation))):
        raise ValueError("CPU combined summary has inconsistent criterion/completion evidence.")
    receipt.update(criterion_status=criterion, quality_status=criterion,
        cpu_replay={"combined_summary": str(path), "combined_summary_sha256": file_hash(path),
                    "criterion_status": criterion, "replay_complete": replay_complete,
                    "continuation_required": continuation})
    incomplete = not receipt.get("capture_complete", False) or not replay_complete or continuation
    receipt["continuation_required"] = incomplete
    receipt["status"] = "needs_continuation" if incomplete else "benchmark_unverified" if criterion == "unverified" else "benchmark_complete"
    return summary


def verify_smoke(root, backend, factory_hash):
    config = json.loads((root/"capture/capture-config.json").read_text())
    if config["factory_source_sha256"] != factory_hash:
        raise ValueError(f"{backend} pilot used a different provider source file.")
    entries = json.loads((root/"capture/record-index.json").read_text())["records"]
    if [(entry["backend"], entry["dataset"], entry["split_id"]) for entry in entries] != [(backend, "churn", "churn/r0f0")]:
        raise ValueError("Each fresh pilot must capture exactly official churn/r0f0.")
    summary = json.loads((root/"evaluation/summary.json").read_text())["backends"][backend]
    failures = json.loads((root/"evaluation/failures.json").read_text())
    if (any(summary["successful_splits_by_budget"][budget] != 1 for budget in ("128", "512", "full"))
            or not summary["official_partitions_verified"]
            or not summary["source_regimes_and_calibration_boundaries_verified"]
            or not summary["all_methods_completed"] or any(row["status"] == "failed" for row in failures)):
        raise RuntimeError(f"{backend} failed its source-verified model/calibration pilot; do not start the sweep.")
    return summary


def verify_task_plan(path, commit):
    plan = json.loads(Path(path).read_text())
    tasks = plan["tasks"]
    identities = {(task["backend"], task["dataset"]) for task in tasks}
    per_backend = all(len({task["dataset"] for task in tasks if task["backend"] == backend}) == 98
                      and sum(len(task["splits"]) for task in tasks if task["backend"] == backend) == 1446
                      for backend in BACKENDS)
    if (len(tasks) != 294 or sum(len(task["splits"]) for task in tasks) != 4338
            or len(identities) != 294 or not per_backend
            or len({task["dataset"] for task in tasks}) != 98
            or {task["backend"] for task in tasks} != set(BACKENDS)
            or plan["workers"] != WORKERS or plan["cpus_per_worker"] != CPUS
            or plan["source_commit"] != commit or plan["official_sha256"] != PINNED_SPLIT_SHA256):
        raise ValueError("Pool task plan does not retain the full pinned three-backend inventory and resource bounds.")
    return {"tasks": 294, "backend_splits": 4338, "datasets": 98, "sha256": file_hash(path)}


def seconds_left(deadline):
    result = deadline - time.monotonic()
    if result <= 0:
        raise TimeoutError("Pool app exhausted its original bootstrap-plus-capture wall budget.")
    return result


def ensure_download(spec, *, deadline, request_id):
    url, target, expected, max_bytes = spec
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if file_hash(target) != expected:
            raise ValueError(f"Previously retained runtime dependency changed: {target}.")
        return {"url": url, "path": str(target), "sha256": expected, "bytes": target.stat().st_size, "reused": True}
    partial = target.with_name(target.name+".partial")
    if partial.exists():
        # Preserve an interrupted transfer; never replace a verified final file.
        partial.rename(target.with_name(target.name+f".interrupted-{request_id}-{time.time_ns()}.partial"))
    try:
        return {**download(url, target, expected, deadline=deadline, max_bytes=max_bytes), "reused": False}
    except TimeoutError as error:
        raise TimeoutError("Pool dependency transfer exceeded the original app wall budget.") from error


PROBE = """import hashlib, importlib.metadata as m, inspect, json, os, platform, sys
import causilo, sdm, tabpfn, torch, pyarrow
from causilo import CausiloClassifier
from calibration_external_kumo import Kumo
from calibration_external_tabpfn import TabPFN
assert m.version('causilo') == '1.5.1'
assert m.version('structured-data-models') == '0.3.0'
assert m.version('tabpfn') == '10.3.0'
assert m.version('scikit-learn') == '1.9.1'
assert torch.cuda.is_available() and torch.cuda.device_count() == 8, 'Expected eight allocated CUDA devices'
devices = [{'name': torch.cuda.get_device_name(i), 'capability': list(torch.cuda.get_device_capability(i)),
            'total_memory': torch.cuda.get_device_properties(i).total_memory} for i in range(8)]
assert all(device == devices[0] for device in devices), 'Record separate configs for different GPU hardware profiles'
factories = {'causilo': CausiloClassifier, 'kumo': Kumo, 'tabpfn': TabPFN}
hashes = {}
for name, factory in factories.items():
    with open(inspect.getsourcefile(factory), 'rb') as stream: hashes[name] = hashlib.file_digest(stream, 'sha256').hexdigest()
info = {'python': platform.python_version(), 'devices': devices,
        'cpu_affinity_count': len(os.sched_getaffinity(0)), 'factory_source_sha256': hashes,
        'packages': {name: m.version(name) for name in ('numpy','pandas','scipy','scikit-learn','torch','pyarrow',
        'causilo','structured-data-models','tabpfn','pydantic','pydantic-core','pydantic-settings',
        'annotated-types','python-dotenv','typing-extensions','typing-inspection')}}
with open(sys.argv[1], 'w') as stream: json.dump(info, stream, indent=2)
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--request-id", required=True)
    parser.add_argument("--output", type=Path, default=Path("/results/calibration-pool"))
    parser.add_argument("--seconds", type=float, default=ENVELOPE_SECONDS)
    parser.add_argument("--parent-request-id")
    parser.add_argument("--input-tree-sha256")
    args = parser.parse_args()
    if not CPU_REPLAY_RESERVE_SECONDS < args.seconds <= ENVELOPE_SECONDS:
        parser.error("--seconds must exceed the reserved 7200 CPU seconds and be no more than 28800 total.")
    if bool(args.parent_request_id) != bool(args.input_tree_sha256):
        parser.error("A continuation binding needs both parent Request ID and input-tree SHA256.")
    if args.parent_request_id and (not re.fullmatch(r"[0-9a-f]{32}", args.parent_request_id)
            or not re.fullmatch(r"[0-9a-f]{64}", args.input_tree_sha256)):
        parser.error("Continuation identity/hash must be exact lowercase hex values.")
    now = time.monotonic()
    started = float(os.environ.get("TFM_CALIBRATION_POOL_STARTED_MONOTONIC", now))
    if not math.isfinite(started) or started > now:
        parser.error("Invalid original Pool app start time.")
    deadline = started + args.seconds
    capture_deadline = deadline - CPU_REPLAY_RESERVE_SECONDS
    commit = resolve_source_commit(args.source_commit)
    identity = job_identity(args.request_id)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    request = output/"requests"/args.request_id
    request.mkdir(parents=True, exist_ok=False)
    workspace = Path(__file__).resolve().parents[5]
    environment = runtime_environment(workspace, output, args.request_id)
    receipt_path = request/"runtime-receipt.json"
    receipt = {"source_commit": commit, **identity, "execution_system": "NUMS Pool", "runtime": IMAGE,
               "scope": "train-only official GPU capture plus same-request CPU calibration replay; criterion requires checked CPU evidence",
               "original_seconds": args.seconds, "started_monotonic": started,
               "cpu_replay_reserved_seconds": CPU_REPLAY_RESERVE_SECONDS,
               "capture_deadline_seconds_from_start": args.seconds-CPU_REPLAY_RESERVE_SECONDS,
               "parent_request_id": args.parent_request_id, "input_tree_sha256": args.input_tree_sha256,
               "scheduler_mapping": "Retain the external NUMS submission receipt; request markers are not scheduler IDs.",
               "criterion_status": "unverified", "quality_status": "unverified; same-request CPU replay pending",
               "capture_complete": False,
               "status": "preparing", "downloads": {}, "attempts": [], "smokes": {}}

    def save():
        atomic_json(receipt_path, receipt)

    def invoke(name, command, *, env=None, limit=None, allowed=(0,)):
        attempt = {"name": name, "command": command, "status": "running"}
        receipt["attempts"].append(attempt)
        save()
        phase_deadline = min(deadline, limit) if limit is not None else capture_deadline
        began = time.monotonic()
        progress("phase_start", phase=name)
        try:
            # Reserve cleanup inside the same original app/phase deadline.
            work_seconds = seconds_left(phase_deadline)-CLEANUP_RESERVE_SECONDS
            if work_seconds <= 0:
                raise TimeoutError("Pool phase lacks a bounded cleanup window in its original deadline.")
            code = run_logged(command, request/(name+".log"), cwd=workspace,
                              env=environment if env is None else env, timeout=work_seconds)
            attempt.update(exit_code=code, status="ok" if code in allowed else "failed")
        except BaseException as error:
            attempt.update(status="failed", error=f"{type(error).__name__}: {error}")
            raise
        finally:
            attempt["seconds"] = time.monotonic()-began
            save()
            progress("phase_complete", phase=name, status=attempt["status"],
                     exit_code=attempt.get("exit_code"), seconds=round(attempt["seconds"], 3))
        if attempt["status"] != "ok":
            raise RuntimeError(f"Pool phase {name} failed; inspect its retained log and receipt.")
        return code

    save()
    try:
        specs = artifact_specs(output)
        for name, spec in specs.items():
            if name.endswith("checkpoint"):
                continue
            receipt["downloads"][name] = ensure_download(spec, deadline=capture_deadline, request_id=args.request_id)
            save()
            progress("dependency_verified", dependency=name, sha256=spec[2],
                     bytes=receipt["downloads"][name]["bytes"], reused=receipt["downloads"][name]["reused"])
        sdk_lock = output/"runtime/locks/sdk-requirements.txt"
        requirements = sdk_requirements(specs)
        if sdk_lock.exists() and sdk_lock.read_text() != requirements:
            raise ValueError("Frozen local SDK requirements differ; use a new result tree.")
        sdk_lock.write_text(requirements)
        receipt["sdk_requirements_sha256"] = file_hash(sdk_lock)
        progress("dependency_verified", dependency="sdk_requirements", sha256=receipt["sdk_requirements_sha256"],
                 bytes=sdk_lock.stat().st_size)
        for name, command in zip(("install-sdks", "install-tabpfn-dependencies"), install_commands(sys.executable, output)):
            invoke(name, command)
        # The lead's tool-only offline contracts run on allocated Linux CPUs,
        # before any newly downloaded model weights or official GPU inference.
        invoke("calibration-contracts", [sys.executable, "-m", "unittest", "discover",
               "-s", str(workspace/"tests"), "-p", "*calibration*.py"],
               limit=min(capture_deadline, time.monotonic()+120))
        runtime_info = request/"runtime-info.json"
        invoke("imports", [sys.executable, "-c", PROBE, str(runtime_info)])
        measured = json.loads(runtime_info.read_text())
        if (measured["factory_source_sha256"]["kumo"] != KUMO_PROVIDER_SHA256
                or measured["factory_source_sha256"]["tabpfn"] != TABPFN_PROVIDER_SHA256):
            raise ValueError("Combined runtime imported a different external provider source.")
        # Provided by the lead's source-verification change; layout is not
        # assumed to be an HF cache. Preserve the original approved filename.
        from .source import find_verified_checkpoint
        causilo_checkpoint = find_verified_checkpoint(CAUSILO_ASSET_ROOT, CAUSILO_CHECKPOINT_SHA256,
                                                      max_candidates=16)
        receipt["causilo_checkpoint"] = {"path": str(causilo_checkpoint), "sha256": CAUSILO_CHECKPOINT_SHA256,
                                         "search_root": str(CAUSILO_ASSET_ROOT), "max_candidates": 16}
        progress("dependency_verified", dependency="causilo_checkpoint", sha256=CAUSILO_CHECKPOINT_SHA256,
                 bytes=causilo_checkpoint.stat().st_size)
        for name in ("kumo_checkpoint", "tabpfn_checkpoint"):
            receipt["downloads"][name] = ensure_download(specs[name], deadline=capture_deadline, request_id=args.request_id)
            save()
            progress("dependency_verified", dependency=name, sha256=specs[name][2],
                     bytes=receipt["downloads"][name]["bytes"], reused=receipt["downloads"][name]["reused"])
        runtime_registry_hash = file_hash(Path("/opt/tabular-eval/runtime/registry.json"))
        config = pool_config(output, commit, sys.executable)
        for backend, spec in backend_specs(output, causilo_checkpoint).items():
            entry = config["backends"][backend]
            provenance = {key: value for key, value in spec.items() if key not in ("factory", "options", "wheel_sha256")}
            provenance.update(model_version=spec["model_version"]+"; "+IMAGE,
                provider_wheel_sha256=spec["wheel_sha256"], **identity, execution_system="NUMS Pool",
                git_commit=commit, seed=19, model_seed=19 if backend == "causilo" else 42,
                cpus_per_worker=CPUS, device=measured["devices"][0]["name"],
                gpu_hardware_profile=measured["devices"][0], python=measured["python"], packages=measured["packages"],
                factory_source_sha256=measured["factory_source_sha256"][backend],
                dataset_revision="beyondarena-inputs:v1", metadata_revision=METADATA_REVISION,
                metadata_sha256=METADATA_SHA256, sdk_requirements_sha256=receipt["sdk_requirements_sha256"],
                external_dependency_lock_sha256=TABPFN_LOCK_SHA256, external_dependency_lock_commit=TABPFN_LOCK_COMMIT,
                registered_runtime_registry_sha256=runtime_registry_hash, scope=receipt["scope"])
            write_config(entry["model_options"], spec["options"])
            write_config(entry["provenance"], provenance, runtime_identity=True)
        # Fresh request-scoped pilots never skip old full-train predictions.
        pilot_environment = {**environment, "CUDA_VISIBLE_DEVICES": environment.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]}
        for backend in BACKENDS:
            root = request/"smokes"/backend
            phase_deadline = min(capture_deadline, time.monotonic()+900)
            capture, evaluate = smoke_commands(config, backend, root)
            invoke("smoke-"+backend+"-capture", capture, env=pilot_environment, limit=phase_deadline)
            invoke("smoke-"+backend+"-evaluation", evaluate, env=pilot_environment, limit=phase_deadline)
            receipt["smokes"][backend] = verify_smoke(root, backend, measured["factory_source_sha256"][backend])
            save()
        write_config(output/"pool-config.json", config)
        invoke("plan", [sys.executable, "-u", "-m", BASE+"pool", "plan", "--config", str(output/"pool-config.json"),
                        "--output", str(output/"task-plan.json")])
        receipt["plan"] = verify_task_plan(output/"task-plan.json", commit)
        command = dispatch_command(sys.executable, output, deadline)
        if command is None:
            receipt.update(status="capture_incomplete", capture_exit_code=None,
                           reason="Less than a 900-second GPU launch window remains before the reserved CPU stage.")
        else:
            code = invoke("dispatch", command, allowed=(0, 2), limit=capture_deadline)
            receipt.update(status="capture_attempted", capture_complete=code == 0, capture_exit_code=code,
                           dispatch_report=str(output/"sweep/dispatch-report.json"))
        # Normal exit 0/2 means the dispatcher has finished its GPU children.
        # Private results stay in this allocation for CPU-only, 3x4-CPU replay.
        save()
        replay = cpu_replay_command(sys.executable, output, commit, args.request_id, deadline)
        if replay is None:
            receipt.update(status="needs_continuation", continuation_required=True,
                           reason="Original app deadline leaves no CPU replay/finalization window.")
        else:
            replay_code = invoke("cpu-replay", replay, env={**environment, "CUDA_VISIBLE_DEVICES": ""},
                                 allowed=(0, 2), limit=deadline)
            record_cpu_summary(receipt, output/"evaluation/requests"/args.request_id/"combined-summary.json")
            receipt["cpu_replay"]["exit_code"] = replay_code
        receipt["elapsed_seconds"] = time.monotonic()-started
        save()
        print(json.dumps(receipt, indent=2), flush=True)
    except Exception as error:
        receipt.update(status="failed", error=f"{type(error).__name__}: {error}", elapsed_seconds=time.monotonic()-started)
        save()
        raise
    if receipt["status"] in ("needs_continuation", "benchmark_unverified"):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
