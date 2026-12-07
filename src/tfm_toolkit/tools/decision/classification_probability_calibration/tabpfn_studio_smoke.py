"""One source-verified TabPFN official churn/r0f0 calibration pilot.

Use the matching Studio manifest in an allocated one-GPU/three-CPU job. Only
TabPFN 10.3.0 and its hash-pinned external settings lock enter a private overlay.
The original approved v3.5 checkpoint retains its filename and checksum. Its
separate noncommercial-research terms apply; arrays stay in private job results.
This one-split pilot provides no complete Core2K success claim and performs no
test-informed tuning. Generic capture and benchmark use the submitted tool's
fixed prefit calibration implementations and canonical train-only seed19 plan.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
import time

from .benchmark import PINNED_REVISION, PINNED_SPLIT_SHA256
from .kumo_studio_smoke import download, environment as private_environment
from .pool_runtime import (
    IMAGE, TABPFN_SDK_URL, TABPFN_SDK_SHA256, TABPFN_PROVIDER_COMMIT,
    TABPFN_PROVIDER_URL, TABPFN_PROVIDER_SHA256, TABPFN_LOCK_COMMIT,
    TABPFN_LOCK_URL, TABPFN_LOCK_SHA256, TABPFN_CHECKPOINT_REVISION,
    TABPFN_CHECKPOINT_FILENAME, TABPFN_CHECKPOINT_URL, TABPFN_CHECKPOINT_SHA256,
    atomic_json, progress, run_logged, verify_smoke,
)
from .provenance import job_identity
from .source import file_hash, resolve_source_commit
from .studio_smoke import METADATA_REVISION, METADATA_SHA256

BASE = "tfm_toolkit.tools.decision.classification_probability_calibration."
FACTORY = "calibration_external_tabpfn:TabPFN"
CPUS, MODEL_SEED, CALIBRATION_SEED = 3, 42, 19
INNER_SECONDS, HARD_SECONDS, CLEANUP_SECONDS = 870, 900, 12


def model_options(checkpoint):
    return {"task": "classification", "checkpoint_path": str(checkpoint),
            "checkpoint_sha256": TABPFN_CHECKPOINT_SHA256, "device": "cuda",
            "random_state": MODEL_SEED, "n_estimators": 8, "fit_mode": "fit_with_cache",
            "inference_precision": "auto", "reuse_model": True}


def setup_commands(python, scratch):
    common = ["/usr/local/bin/uv", "pip", "install", "--python", python,
              "--target", str(scratch/"sdk"), "--no-deps", "--require-hashes", "--only-binary", ":all:"]
    return [*common, "--offline", "-r", str(scratch/"sdk-requirements.txt")], \
           [*common, "-r", str(scratch/"tabpfn-overlay.lock")]


def commands(output, commit, python):
    common = ["--asset-root", "/inputs/beyondarena/data", "--official-splits", str(output/"split-results.csv"),
              "--metadata", str(output/"BeyondArena_tasks_metadata.csv"), "--metadata-sha256", METADATA_SHA256,
              "--metadata-revision", METADATA_REVISION, "--source-commit", commit, "--seed", str(CALIBRATION_SEED)]
    capture = [python, "-u", "-m", BASE+"core2k", *common, "--backend", "tabpfn", "--factory", FACTORY,
               "--model-options", str(output/"model-options.json"), "--provenance", str(output/"provenance.json"),
               "--cpus", str(CPUS), "--dataset", "churn", "--max-splits", "1", "--output", str(output/"capture")]
    evaluate = [python, "-u", "-m", BASE+"benchmark", *common,
                "--capture-dir", str(output/"capture"), "--output", str(output/"evaluation")]
    return capture, evaluate


def phase_seconds(deadline, *, now=None):
    remaining = deadline-(time.monotonic() if now is None else now)-CLEANUP_SECONDS
    if remaining <= 0:
        raise TimeoutError("TabPFN pilot has no bounded phase/cleanup window remaining.")
    return remaining


def verify_results(output):
    report = verify_smoke(output, "tabpfn", TABPFN_PROVIDER_SHA256)
    rows = json.loads((output/"evaluation/scores.json").read_text())
    methods = {"raw", "sigmoid", "isotonic", "temperature", "beta", "conventional_policy", "blend"}
    if (len(rows) != 21 or {(row["budget"], row["method"]) for row in rows}
            != {(budget, method) for budget in ("128", "512", "full") for method in methods}
            or any((row["backend"], row["dataset"], row["split_id"]) != ("tabpfn", "churn", "churn/r0f0") for row in rows)):
        raise ValueError("TabPFN pilot must retain all seven methods at all three canonical budgets.")
    for budget in ("128", "512", "full"):
        counts = {row["n_calibration_labels"] for row in rows if row["budget"] == budget}
        if len(counts) != 1 or (budget != "full" and counts != {int(budget)}) or (budget == "full" and min(counts) < 512):
            raise ValueError("TabPFN pilot realized inconsistent or ineligible calibration label counts.")
    return report


PROBE = """import hashlib, importlib.metadata as m, inspect, json, platform, sys
import tabpfn, torch, pyarrow
from calibration_external_tabpfn import TabPFN
assert m.version('tabpfn') == '10.3.0'
assert m.version('scikit-learn') == '1.9.1'
assert torch.cuda.is_available() and torch.cuda.device_count() == 1, 'Expected one allocated CUDA device'
with open(inspect.getsourcefile(TabPFN), 'rb') as stream: source_hash = hashlib.file_digest(stream,'sha256').hexdigest()
assert source_hash == sys.argv[2], 'External provider source hash differs'
info = {'device': torch.cuda.get_device_name(0), 'python': platform.python_version(),
        'factory_source_sha256': source_hash,
        'gpu_hardware_profile': {'capability': list(torch.cuda.get_device_capability(0)),
                                'total_memory': torch.cuda.get_device_properties(0).total_memory},
        'packages': {name: m.version(name) for name in ('numpy','pandas','scipy','scikit-learn','torch','pyarrow',
        'tabpfn','pydantic','pydantic-core','pydantic-settings','annotated-types','python-dotenv','typing-extensions','typing-inspection')}}
with open(sys.argv[1], 'w') as stream: json.dump(info,stream,indent=2)
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--request-id", required=True)
    args = parser.parse_args()
    deadline = time.monotonic()+INNER_SECONDS
    commit = resolve_source_commit(args.source_commit)
    identity = job_identity(args.request_id)
    allocation = os.environ.get("SLURM_CPUS_PER_TASK")
    if allocation and int(allocation) < CPUS:
        raise RuntimeError("TabPFN pilot requires a three-CPU allocation.")
    output = Path(os.environ.get("NUMS_RESULT_DIR", "/results"))/"calibration-tabpfn-smoke"
    output.mkdir(parents=True, exist_ok=True)
    receipt_path = output/"tabpfn-smoke-receipt.json"
    if receipt_path.exists():
        raise RuntimeError("Use a fresh result directory and preserve the previous TabPFN pilot receipt.")
    workspace = Path(__file__).resolve().parents[5]
    scratch = Path(tempfile.mkdtemp(prefix="tfm-calibration-tabpfn-", dir=os.environ.get("TMPDIR", "/tmp")))
    (scratch/"provider-source").mkdir()
    environment = private_environment(workspace, scratch)
    environment.update(NUMS_REQUEST_ID=args.request_id, TABPFN_DISABLE_TELEMETRY="1",
                       NUMEXPR_NUM_THREADS=str(CPUS), ARROW_NUM_THREADS=str(CPUS), XDG_CACHE_HOME=str(scratch/"cache"))
    receipt = {"source_commit": commit, **identity, "runtime": IMAGE, "cpus": CPUS,
               "inner_wall_budget_seconds": INNER_SECONDS, "hard_envelope_seconds": HARD_SECONDS,
               "scheduler_mapping": "Retain the external submission receipt; request markers are not scheduler IDs.",
               "scope": "private one official churn/r0f0 pilot; complete Core2K criterion unverified",
               "status": "preparing", "downloads": {}, "attempts": []}

    def save():
        atomic_json(receipt_path, receipt)

    def fetch(name, url, target, expected, max_bytes=20*1024**2):
        receipt["downloads"][name] = {"url": url, "sha256": expected, "status": "running"}
        save()
        try:
            receipt["downloads"][name] = {**download(url, target, expected, deadline=deadline, max_bytes=max_bytes),
                                           "status": "verified"}
        except Exception as error:
            receipt["downloads"][name].update(status="failed", error=f"{type(error).__name__}: {error}")
            save()
            raise
        save()
        progress("dependency_verified", dependency=name, sha256=expected, bytes=receipt["downloads"][name]["bytes"])

    def invoke(name, command):
        attempt = {"name": name, "command": command, "status": "running"}
        receipt["attempts"].append(attempt)
        save()
        began = time.monotonic()
        progress("phase_start", phase=name)
        try:
            code = run_logged(command, output/(name+".log"), cwd=workspace, env=environment,
                              timeout=phase_seconds(deadline), term_grace=5)
            attempt.update(exit_code=code, status="ok" if code == 0 else "failed")
        except BaseException as error:
            attempt.update(status="failed", error=f"{type(error).__name__}: {error}")
            raise
        finally:
            attempt["seconds"] = time.monotonic()-began
            save()
            progress("phase_complete", phase=name, status=attempt["status"], exit_code=attempt.get("exit_code"))
        if attempt["status"] != "ok":
            raise RuntimeError(f"TabPFN phase {name} failed; inspect its retained log and receipt.")

    save()
    try:
        wheel = scratch/"tabpfn-10.3.0-py3-none-any.whl"
        fetch("sdk", TABPFN_SDK_URL, wheel, TABPFN_SDK_SHA256)
        fetch("dependency_lock", TABPFN_LOCK_URL, scratch/"tabpfn-overlay.lock", TABPFN_LOCK_SHA256, max_bytes=1024**2)
        fetch("provider", TABPFN_PROVIDER_URL, scratch/"provider-source/calibration_external_tabpfn.py", TABPFN_PROVIDER_SHA256, max_bytes=1024**2)
        fetch("metadata", "https://raw.githubusercontent.com/autogluon/tabarena/"+METADATA_REVISION+
              "/packages/tabarena/src/tabarena/benchmark/task/metadata/sources/data/BeyondArena_tasks_metadata.csv",
              output/"BeyondArena_tasks_metadata.csv", METADATA_SHA256)
        fetch("official_splits", f"https://huggingface.co/nums-ai/causilo-1.5/resolve/{PINNED_REVISION}/benchmarks/beyondarena/split-results.csv",
              output/"split-results.csv", PINNED_SPLIT_SHA256)
        sdk_lock = scratch/"sdk-requirements.txt"
        sdk_lock.write_text(f"tabpfn @ {wheel.as_uri()} --hash=sha256:{TABPFN_SDK_SHA256}\n")
        for name, command in zip(("setup-sdk", "setup-dependencies"), setup_commands(sys.executable, scratch)):
            invoke(name, command)
        runtime_info = output/"runtime-info.json"
        invoke("imports", [sys.executable, "-c", PROBE, str(runtime_info), TABPFN_PROVIDER_SHA256])
        checkpoint = scratch/TABPFN_CHECKPOINT_FILENAME
        fetch("checkpoint", TABPFN_CHECKPOINT_URL, checkpoint, TABPFN_CHECKPOINT_SHA256, max_bytes=900*1024**2)
        measured = json.loads(runtime_info.read_text())
        provenance = {"model_version": "Prior-Labs TabPFN 3.5 original; tabpfn==10.3.0; "+IMAGE,
            "execution_mode": "local original v3.5; eight fixed estimators; seed42; fit_with_cache; auto-scale disabled; one preprocessing job; limits enforced; reuse_model=True",
            **measured, **identity, "git_commit": commit, "seed": CALIBRATION_SEED, "model_seed": MODEL_SEED,
            "dataset_revision": "beyondarena-inputs:v1", "checkpoint_revision": TABPFN_CHECKPOINT_REVISION,
            "checkpoint_sha256": TABPFN_CHECKPOINT_SHA256, "provider_wheel_sha256": TABPFN_SDK_SHA256,
            "provider_source_commit": TABPFN_PROVIDER_COMMIT, "provider_source_sha256": TABPFN_PROVIDER_SHA256,
            "external_dependency_lock_commit": TABPFN_LOCK_COMMIT, "external_dependency_lock_sha256": TABPFN_LOCK_SHA256,
            "sdk_requirements_sha256": file_hash(sdk_lock), "scope": receipt["scope"]}
        atomic_json(output/"model-options.json", model_options(checkpoint))
        atomic_json(output/"provenance.json", provenance)
        capture, evaluate = commands(output, commit, sys.executable)
        invoke("capture", capture)
        # All fitting remains in the submitted benchmark/calibration modules;
        # the pilot never adjusts a method after observing its test metrics.
        invoke("evaluation", evaluate)
        report = verify_results(output)
        receipt.update(status="complete", criterion_status=report["criterion_status"],
                       summary="evaluation/summary.json", score_rows=21,
                       elapsed_seconds=INNER_SECONDS-(deadline-time.monotonic()))
        save()
        print(json.dumps(report, indent=2), flush=True)
    except Exception as error:
        receipt.update(status="failed", error=f"{type(error).__name__}: {error}")
        save()
        raise


if __name__ == "__main__":
    main()
