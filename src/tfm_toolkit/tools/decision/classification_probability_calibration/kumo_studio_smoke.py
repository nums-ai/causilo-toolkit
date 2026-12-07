"""One official Kumo classification split in tabular-eval-runtime:v1.

The private SDK overlay and classifier download use exact hashes. The standalone
provider is an external runtime source dependency at a fixed toolkit commit;
it is fetched into scratch, never incorporated into this branch's shared API.
Weights: NVIDIA Kumo-Tabular v1.0.1 small classifier, OpenMDW-1.1 terms at
https://huggingface.co/nvidia/Kumo-Tabular/blob/3c3e10bbdb590ace29e7026847f92db3c603096d/LICENSE.

Run only through kumo_studio_smoke.yaml inside an allocated Studio GPU job.
The manifest bounds setup, inference and evaluation to 15 minutes in total.
This is a private one-split pilot, not full backend support or adoption evidence.
Studio request IDs are recorded as request markers when scheduler environment
is absent; the lead must retain the submission receipt mapping to the real job.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import urllib.request

from .benchmark import PINNED_REVISION, PINNED_SPLIT_SHA256
from .source import file_hash, resolve_source_commit
from .studio_smoke import METADATA_REVISION, METADATA_SHA256, job_identity

SDK_URL = "https://files.pythonhosted.org/packages/be/d3/3cb8754bae8b7b49a519725eb00a6bad72287f6f38c9a4ac03fc58f55db0/structured_data_models-0.3.0-py3-none-any.whl"
SDK_SHA256 = "f7e397fd312be980dfcd4a6c7b30bd99ab588171e1f0b0bd4c7d74b5645e291c"
PROVIDER_COMMIT = "c7e13d1a5b49a29f49842e6db61e91891ec7d50d"
PROVIDER_URL = f"https://raw.githubusercontent.com/nums-ai/tfm-toolkit/{PROVIDER_COMMIT}/src/tfm_toolkit/backends/kumo.py"
PROVIDER_SHA256 = "0e0e41c27776f64086590cec2c9579d53b0684ad3b1da23ac388bd12dd070fa0"
CHECKPOINT_REVISION = "3c3e10bbdb590ace29e7026847f92db3c603096d"
CHECKPOINT_SHA256 = "1ff91f484e19021aaf7d9eff6cc07e6d95a60b4aaad473e83e2ab2c3bfd2b617"
CHECKPOINT_URL = f"https://huggingface.co/nvidia/Kumo-Tabular/resolve/{CHECKPOINT_REVISION}/small/classifier.pt"
FACTORY = "calibration_external_kumo:Kumo"
CALIBRATION_SEED = 19
MODEL_SEED = 42
CPUS = 3
SECONDS = 14 * 60 + 30
BASE_MODULE = "tfm_toolkit.tools.decision.classification_probability_calibration."


def model_options(checkpoint):
    return {"task": "classification", "checkpoint_path": str(checkpoint), "size": "small",
            "device": "cuda", "seed": MODEL_SEED, "num_estimators": 8,
            "estimator_batch_size": 1, "reuse_model": True}


def environment(workspace, scratch, inherited=None):
    result = dict(os.environ if inherited is None else inherited)
    result.update(PYTHONPATH=os.pathsep.join(str(path) for path in
                  (scratch / "sdk", scratch / "provider-source", workspace / "src")),
                  OMP_NUM_THREADS=str(CPUS), OPENBLAS_NUM_THREADS=str(CPUS), MKL_NUM_THREADS=str(CPUS),
                  HF_HOME=str(scratch / "hf"), HF_HUB_OFFLINE="1", UV_CACHE_DIR=str(scratch / "uv-cache"))
    return result


def setup_command(python, scratch, wheel):
    return ["/usr/local/bin/uv", "pip", "install", "--python", python,
            "--target", str(scratch / "sdk"), "--no-deps", "--offline", str(wheel)]


def commands(output, commit, python):
    """Use the same generic canonical split planner and verified evaluator."""
    common = ["--asset-root", "/inputs/beyondarena/data",
              "--official-splits", str(output / "split-results.csv"),
              "--metadata", str(output / "BeyondArena_tasks_metadata.csv"),
              "--metadata-sha256", METADATA_SHA256, "--metadata-revision", METADATA_REVISION,
              "--source-commit", commit, "--seed", str(CALIBRATION_SEED)]
    capture = [python, "-u", "-m", BASE_MODULE + "core2k", *common,
               "--backend", "kumo", "--factory", FACTORY,
               "--model-options", str(output / "model-options.json"),
               "--provenance", str(output / "provenance.json"),
               "--cpus", str(CPUS), "--dataset", "churn", "--max-splits", "1",
               "--output", str(output / "capture")]
    evaluate = [python, "-u", "-m", BASE_MODULE + "benchmark", *common,
                "--capture-dir", str(output / "capture"), "--output", str(output / "evaluation")]
    return capture, evaluate


def remaining(deadline):
    seconds = deadline - time.monotonic()
    if seconds <= 0:
        raise TimeoutError("Kumo smoke exceeded its shared setup/inference/evaluation budget.")
    return seconds


def download(url, target, expected, *, deadline, max_bytes=20 * 1024 * 1024):
    """Hash the exact bounded download before making its final path available."""
    target = Path(target)
    temporary = target.with_name(target.name + ".partial")
    digest = hashlib.sha256()
    size = 0
    with urllib.request.urlopen(url, timeout=min(60, remaining(deadline))) as source, temporary.open("xb") as stream:
        while True:
            remaining(deadline)
            block = source.read(1024 * 1024)
            if not block:
                break
            size += len(block)
            if size > max_bytes:
                raise ValueError(f"Pinned download exceeds its size bound: {target.name}.")
            digest.update(block)
            stream.write(block)
    actual = digest.hexdigest()
    if actual != expected:
        raise ValueError(f"Pinned download checksum mismatch for {target.name}: {actual} != {expected}.")
    temporary.replace(target)
    return {"url": url, "sha256": actual, "bytes": size, "path": str(target)}


def verify_results(output):
    config = json.loads((output / "capture/capture-config.json").read_text())
    if config["factory_source_sha256"] != PROVIDER_SHA256:
        raise ValueError("Capture did not retain the pinned external provider source hash.")
    index = json.loads((output / "capture/record-index.json").read_text())
    identities = [(entry["backend"], entry["dataset"], entry["split_id"]) for entry in index["records"]]
    if identities != [("kumo", "churn", "churn/r0f0")]:
        raise ValueError("Kumo smoke must capture exactly the official churn/r0f0 split.")
    summary = json.loads((output / "evaluation/summary.json").read_text())
    report = summary["backends"]["kumo"]
    failures = json.loads((output / "evaluation/failures.json").read_text())
    if (any(report["successful_splits_by_budget"][budget] != 1 for budget in ("128", "512", "full"))
            or not report["official_partitions_verified"]
            or not report["source_regimes_and_calibration_boundaries_verified"]
            or not report["all_methods_completed"]
            or any(row["status"] == "failed" for row in failures)):
        raise RuntimeError("Kumo smoke did not complete source-verified capture and every calibration budget.")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--request-id", required=True, help="Exact 32-character Studio request ID; retain its scheduler mapping")
    args = parser.parse_args()
    deadline = time.monotonic() + SECONDS
    commit = resolve_source_commit(args.source_commit)
    identity = job_identity(args.request_id)
    allocation = os.environ.get("SLURM_CPUS_PER_TASK")
    if allocation and int(allocation) < CPUS:
        raise RuntimeError("Kumo smoke requires an allocation of three CPUs.")
    output = Path(os.environ.get("NUMS_RESULT_DIR", "/results")) / "calibration-kumo-smoke"
    output.mkdir(parents=True, exist_ok=True)
    receipt_path = output / "kumo-smoke-receipt.json"
    if receipt_path.exists():
        raise RuntimeError("Use a new result directory; preserve the existing Kumo smoke receipt.")
    workspace = Path(__file__).resolve().parents[5]
    scratch = Path(tempfile.mkdtemp(prefix="tfm-calibration-kumo-", dir=os.environ.get("TMPDIR", "/tmp")))
    (scratch / "provider-source").mkdir()
    run_environment = environment(workspace, scratch)
    receipt = {"source_commit": commit, **identity, "scheduler_job_id": os.environ.get("SLURM_JOB_ID"),
               "scheduler_mapping": "Retain the external Studio submission receipt; a request marker is not a scheduler ID.",
               "runtime": "tabular-eval-runtime:v1", "cpus": CPUS, "wall_budget_seconds": SECONDS,
               "scope": "private one-split official churn/r0f0 pilot; full criterion unverified",
               "scratch": str(scratch), "status": "running", "downloads": {}, "attempts": []}

    def save():
        temporary = receipt_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(receipt, indent=2, allow_nan=False))
        temporary.replace(receipt_path)

    def fetch(name, url, path, checksum, max_bytes=20*1024*1024):
        receipt["downloads"][name] = {"url": url, "sha256": checksum, "status": "running"}
        save()
        try:
            receipt["downloads"][name] = {**download(url, path, checksum, deadline=deadline, max_bytes=max_bytes),
                                           "status": "verified"}
        except Exception as error:
            receipt["downloads"][name].update(status="failed", error=f"{type(error).__name__}: {error}")
            save()
            raise
        save()

    def invoke(name, command):
        attempt = {"name": name, "command": command, "status": "running"}
        receipt["attempts"].append(attempt)
        save()
        start = time.monotonic()
        with (output / f"{name}.log").open("x") as log:
            try:
                result = subprocess.run(command, env=run_environment, cwd=workspace, stdout=log,
                                        stderr=subprocess.STDOUT, timeout=remaining(deadline))
                attempt.update(exit_code=result.returncode, status="ok" if result.returncode == 0 else "failed")
            except subprocess.TimeoutExpired:
                attempt.update(exit_code=None, status="timeout")
            except Exception as error:
                attempt.update(exit_code=None, status="failed", error=f"{type(error).__name__}: {error}")
                raise
            finally:
                attempt["seconds"] = time.monotonic() - start
                save()
        if attempt["status"] != "ok":
            raise RuntimeError(f"Kumo smoke {name} failed; inspect {name}.log and the retained receipt.")

    save()
    try:
        wheel = scratch / "structured_data_models-0.3.0-py3-none-any.whl"
        fetch("sdk", SDK_URL, wheel, SDK_SHA256)
        invoke("setup", setup_command(sys.executable, scratch, wheel))
        runtime_info = output / "runtime-info.json"
        probe = """import importlib.metadata as m, json, sys
import sdm, torch, pyarrow
assert m.version('structured-data-models') == '0.3.0'
assert m.version('scikit-learn') == '1.9.1'
assert torch.cuda.is_available(), 'Allocated CUDA device is unavailable'
info = {'device': torch.cuda.get_device_name(0), 'python': sys.version,
        'packages': {name: m.version(name) for name in
        ('numpy','pandas','scipy','scikit-learn','torch','pyarrow','structured-data-models')}}
with open(sys.argv[1], 'w') as stream: json.dump(info, stream, indent=2)
"""
        invoke("imports", [sys.executable, "-c", probe, str(runtime_info)])
        fetch("provider", PROVIDER_URL, scratch / "provider-source/calibration_external_kumo.py", PROVIDER_SHA256)
        checkpoint = scratch / "classifier.pt"
        fetch("classifier", CHECKPOINT_URL, checkpoint, CHECKPOINT_SHA256, max_bytes=120*1024*1024)
        fetch("metadata", "https://raw.githubusercontent.com/autogluon/tabarena/"
              f"{METADATA_REVISION}/packages/tabarena/src/tabarena/benchmark/task/metadata/sources/data/"
              "BeyondArena_tasks_metadata.csv", output / "BeyondArena_tasks_metadata.csv", METADATA_SHA256)
        fetch("official_splits", f"https://huggingface.co/nums-ai/causilo-1.5/resolve/{PINNED_REVISION}/"
              "benchmarks/beyondarena/split-results.csv", output / "split-results.csv", PINNED_SPLIT_SHA256)
        runtime = json.loads(runtime_info.read_text())
        provenance = {"model_version": "nvidia/Kumo-Tabular v1.0.1; structured-data-models==0.3.0; tabular-eval-runtime:v1",
                      "execution_mode": "local small cached fit; eight estimators; batch one; model seed 42; reuse_model=True",
                      **runtime, **identity, "scheduler_job_id": os.environ.get("SLURM_JOB_ID"),
                      "git_commit": commit, "seed": CALIBRATION_SEED, "model_seed": MODEL_SEED,
                      "dataset_revision": "beyondarena-inputs:v1", "checkpoint_revision": CHECKPOINT_REVISION,
                      "checkpoint_sha256": CHECKPOINT_SHA256, "provider_wheel_sha256": SDK_SHA256,
                      "provider_source_commit": PROVIDER_COMMIT, "provider_source_sha256": PROVIDER_SHA256,
                      "provider_source_url": PROVIDER_URL, "scope": receipt["scope"]}
        (output / "model-options.json").write_text(json.dumps(model_options(checkpoint), indent=2))
        (output / "provenance.json").write_text(json.dumps(provenance, indent=2))
        capture_command, evaluate_command = commands(output, commit, sys.executable)
        invoke("capture", capture_command)
        invoke("evaluation", evaluate_command)
        summary = verify_results(output)
        receipt.update(status="complete", criterion_status=summary["criterion_status"],
                       summary="evaluation/summary.json", elapsed_seconds=SECONDS-remaining(deadline))
        save()
        print(json.dumps(summary["backends"]["kumo"], indent=2), flush=True)
    except Exception as error:
        receipt.update(status="failed", error=f"{type(error).__name__}: {error}")
        save()
        raise


if __name__ == "__main__":
    main()
