"""Pinned one-split Causilo pilot in the approved registered Studio runtime.

All inference uses the generic capture factory. This config is an explicit
reference backend mode, not an executed-support claim for other providers.
"""
import importlib.metadata
import argparse
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import urllib.request

from .source import file_hash, resolve_source_commit

METADATA_REVISION = "51f76f86f6d9550560d315da80d3f805b2c6697e"
METADATA_SHA256 = "5158cfa427771ee76302e764aafc649aabdc675aabc21dd65a93dafb265c1208"
CHECKPOINT_REVISION = "4ca2275bae85014a19422e8c18fcf8f24c5c14e1"


def job_identity(request_id=None, environ=None):
    """Record managed-container identity without assuming Slurm env forwarding."""
    environ = os.environ if environ is None else environ
    inherited = environ.get("NUMS_REQUEST_ID")
    for value in (request_id, inherited):
        if value is not None and not re.fullmatch(r"[0-9a-f]{32}", value):
            raise ValueError("Expected the exact 32-character Studio request ID.")
    if request_id and inherited and request_id != inherited:
        raise ValueError("Explicit and inherited Studio request IDs disagree.")
    request_id = request_id or inherited
    scheduler_id = environ.get("SLURM_JOB_ID")
    if not scheduler_id and not request_id:
        raise RuntimeError("Supply --request-id when the managed job omits scheduler identity.")
    return {"job_id": scheduler_id or f"request:{request_id}",
            "request_id": request_id,
            "job_identity_source": "SLURM_JOB_ID" if scheduler_id else "Studio request ID"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-commit")
    parser.add_argument("--request-id", help="Exact submission ID when managed containers omit Slurm env")
    args = parser.parse_args()
    commit = resolve_source_commit(args.source_commit)
    import torch
    from .benchmark import PINNED_REVISION, PINNED_SPLIT_SHA256
    if importlib.metadata.version("causilo") != "1.5.1":
        raise RuntimeError("Reference smoke requires Causilo 1.5.1 in the registered runtime.")
    identity = job_identity(args.request_id)
    output = Path(os.environ.get("NUMS_RESULT_DIR", "/results")) / "calibration-smoke"
    output.mkdir(parents=True, exist_ok=True)
    metadata = output / "BeyondArena_tasks_metadata.csv"
    official = output / "split-results.csv"
    urls = [(metadata, "https://raw.githubusercontent.com/autogluon/tabarena/"
        f"{METADATA_REVISION}/packages/tabarena/src/tabarena/benchmark/task/metadata/sources/data/"
        "BeyondArena_tasks_metadata.csv", METADATA_SHA256),
        (official, f"https://huggingface.co/nums-ai/causilo-1.5/resolve/{PINNED_REVISION}/"
         "benchmarks/beyondarena/split-results.csv", PINNED_SPLIT_SHA256)]
    for path, url, expected in urls:
        urllib.request.urlretrieve(url, path)
        if file_hash(path) != expected:
            raise ValueError(f"Pinned benchmark metadata checksum mismatch: {path.name}.")
    checkpoint = Path("/inputs/causilo-weights/data/hub/models--nums-ai--causilo-1.5/snapshots")
    checkpoint /= CHECKPOINT_REVISION + "/classifier/model.safetensors"
    if not checkpoint.is_file():
        raise RuntimeError("Approved checkpoint input does not contain the pinned classifier file.")
    model_options = {"mode": "light", "n_estimators": 1, "device": "cuda", "random_state": 19,
                     "checkpoint_path": str(checkpoint), "use_kv_cache": False}
    options_file = output / "model-options.json"
    options_file.write_text(json.dumps(model_options, indent=2))
    provenance = {"model_version": "causilo==1.5.1; tabular-eval-runtime:v1", "git_commit": commit,
                  "execution_mode": "local light n_estimators=1 use_kv_cache=False",
                  "device": torch.cuda.get_device_name(0), **identity, "seed": 19,
                  "dataset_revision": "beyondarena-inputs:v1",
                  "checkpoint_revision": CHECKPOINT_REVISION,
                  "provider_wheel_sha256": "9d4c82528162404d77612ea5fde71978417ae708e1c278e2723ae499d7f27e77",
                  "checkpoint_sha256": file_hash(checkpoint), "python": platform.python_version(),
                  "packages": {name: importlib.metadata.version(name) for name in
                               ("numpy", "pandas", "scipy", "scikit-learn", "causilo", "torch")},
                  "scope": "pilot; one official churn split; no full criterion claim"}
    provenance_file = output / "provenance.json"
    provenance_file.write_text(json.dumps(provenance, indent=2))
    base = "tfm_toolkit.tools.decision.classification_probability_calibration."
    common = ["--asset-root", "/inputs/beyondarena/data", "--official-splits", str(official),
              "--metadata", str(metadata), "--metadata-sha256", METADATA_SHA256,
              "--metadata-revision", METADATA_REVISION, "--source-commit", commit]
    capture = output / "capture"
    subprocess.run([sys.executable, "-u", "-m", base+"core2k", *common,
                    "--backend", "causilo", "--factory", "causilo:CausiloClassifier",
                    "--model-options", str(options_file), "--provenance", str(provenance_file),
                    "--cpus", "3", "--dataset", "churn", "--max-splits", "1",
                    "--output", str(capture)], check=True)
    subprocess.run([sys.executable, "-u", "-m", base+"benchmark", *common,
                    "--capture-dir", str(capture), "--output", str(output/"evaluation")], check=True)
    summary = json.loads((output/"evaluation"/"summary.json").read_text())["backends"]["causilo"]
    failures = json.loads((output/"evaluation"/"failures.json").read_text())
    print(json.dumps(summary, indent=2), flush=True)
    if (summary["successful_splits_by_budget"]["full"] != 1
            or any(row["status"] == "failed" for row in failures)):
        raise RuntimeError("Model smoke did not complete capture and all calibration methods; inspect retained failures.")


if __name__ == "__main__":
    main()
