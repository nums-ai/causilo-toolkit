"""Bounded portable GPU pilot with pinned SDK wheels and read-only weights.

Launch with the registered image's controller Python in isolated mode (-I).
The worker benchmark uses its measured TabArena Python plus a private overlay.
No dependency or checkpoint is installed into the shared image.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time
import urllib.request


WHEELS = {
    "causilo-1.5.1-py3-none-any.whl": (
        "https://files.pythonhosted.org/packages/88/a1/c9c9ff9f90b7f49ee63529572054eef6ef7d5d76b757eb181ebb628d1d70/causilo-1.5.1-py3-none-any.whl",
        "9d4c82528162404d77612ea5fde71978417ae708e1c278e2723ae499d7f27e77"),
    "data_foundry-0.0.6.dev20261130213201-py3-none-any.whl": (
        "https://files.pythonhosted.org/packages/87/5c/96d00f7d39265d6133e38f7b4a7f3fed5385572171467f4b9e65bb199bf9/data_foundry-0.0.6.dev20261130213201-py3-none-any.whl",
        "34f935a9da63337eebd2577b34f85e1b51a4c0168e8a2129e890ff95e336b911"),
}
CHECKPOINTS = {
    "regression": "0f4e40f1ca671dd5d85cbb159e7e638606274f02bc73cdf861265a10fedbf3be",
    "classification": "b378d856b0d4cf894426b5d2023db186c44b5e0d1b9261046ccb1f433bc99bf2",
}
MANIFEST_URL = "https://huggingface.co/nums-ai/causilo-1.5/resolve/ec07168e1df86ba4b008ab6c11fdc2056f1f8ffb/benchmarks/beyondarena/split-results.csv"
MANIFEST_SHA256 = "9d384edf87b010b02bd1317e30c2b88db378b9d8d73558256f5c651c5b855d84"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download(url, target, expected, max_bytes=20 * 1024 * 1024):
    with urllib.request.urlopen(url, timeout=60) as source, target.open("xb") as output:
        size = 0
        while block := source.read(1024 * 1024):
            size += len(block)
            if size > max_bytes:
                raise ValueError("Unexpectedly large SDK/manifest download.")
            output.write(block)
    if sha256(target) != expected:
        raise ValueError(f"Pinned download checksum mismatch: {target.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code-revision", required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", args.code_revision):
        parser.error("Use the frozen submission's 40-character source commit.")
    workspace = Path(__file__).resolve().parents[5]
    output = Path(os.environ.get("NUMS_RESULT_DIR", "/results"))
    output.mkdir(parents=True, exist_ok=True)
    scratch = Path(os.environ.get("TMPDIR", "/tmp")) / "context-selection-runtime"
    scratch.mkdir(parents=True, exist_ok=False)
    receipt = {"code_revision": args.code_revision, "job_id": os.environ.get("SLURM_JOB_ID"),
               "scope": "pilot-not-full-adoption-gate", "attempts": [],
               "wheel_sha256": {name: values[1] for name, values in WHEELS.items()}}

    def save():
        (output / "portable-run.json").write_text(json.dumps(receipt, indent=2) + "\n")

    def invoke(name, command, environment):
        attempt = {"name": name, "command": command, "status": "running"}
        receipt["attempts"].append(attempt)
        save()
        start = time.monotonic()
        with (output / f"{name}.log").open("x") as log:
            try:
                process = subprocess.run(command, env=environment, cwd=workspace,
                    stdout=log, stderr=subprocess.STDOUT, timeout=600)
                attempt.update(status="ok" if process.returncode == 0 else "failed", exit_code=process.returncode)
            except subprocess.TimeoutExpired:
                attempt.update(status="timeout", exit_code=None)
        attempt["seconds"] = time.monotonic() - start
        save()
        print(json.dumps(attempt), flush=True)
        return attempt["status"] == "ok"

    registry = json.loads(Path("/opt/tabular-eval/runtime/registry.json").read_text())
    selected = registry.get("beyondarena", registry.get("tabarena"))
    if not selected or not Path(selected["python"]).exists():
        raise RuntimeError("Registered image lacks its declared BeyondArena/TabArena Python.")
    python = selected["python"]
    receipt["provider_python"] = python
    overlay = scratch / "provider-deps"
    wheels = []
    for name, (url, checksum) in WHEELS.items():
        target = scratch / name
        download(url, target, checksum)
        wheels.append(str(target))
    environment = dict(os.environ)
    environment.update(PYTHONPATH=f"{overlay}{os.pathsep}{workspace / 'src'}",
        OMP_NUM_THREADS=os.environ.get("SLURM_CPUS_PER_TASK", "6"),
        OPENBLAS_NUM_THREADS="1", HF_HOME=str(scratch / "hf"),
        DATA_FOUNDRY_CACHE=str(scratch / "data-foundry"))
    if not invoke("setup", ["/usr/local/bin/uv", "pip", "install", "--python", python,
        "--target", str(overlay), "--no-deps", *wheels, "psutil==7.2.2"], environment):
        raise SystemExit("Private SDK overlay setup failed; see setup.log.")
    paths = list(Path("/inputs/checkpoints/data").rglob("*.safetensors"))
    if not paths or len(paths) > 16:
        raise RuntimeError("Unexpected read-only checkpoint asset layout.")
    indexed = {sha256(path): path for path in paths}
    checkpoints = {}
    for task, expected in CHECKPOINTS.items():
        if expected not in indexed:
            raise RuntimeError(f"Approved {task} checkpoint hash not found in mounted asset.")
        checkpoints[task] = indexed[expected]
    receipt["checkpoints"] = {task: {"path": str(path), "sha256": CHECKPOINTS[task]} for task, path in checkpoints.items()}
    save()
    manifest = scratch / "split-results.csv"
    download(MANIFEST_URL, manifest, MANIFEST_SHA256)
    module = "tfm_toolkit.tools.context.per_query_context_selection"
    benchmark = [python, "-u", "-m", f"{module}.gpu_benchmark", "--device", "cuda",
                 "--backend", "causilo", "--code-revision", args.code_revision]
    offline = {**environment, "HF_HUB_OFFLINE": "1"}
    for name, reuse in (("generated-direct", False), ("generated-resident", True)):
        command = [*benchmark, "--smoke", "--pool-rows", "512", "--k", "64", "--queries", "32",
                   "--checkpoint", str(checkpoints["regression"]), "--output", str(output / name)]
        if reuse:
            command.append("--reuse-model")
        invoke(name, command, offline)
    for dataset, task, license_url in (
        ("concrete_compressive_strength", "regression", "https://doi.org/10.24432/C5PK67"),
        ("blood_transfusion", "classification", "https://doi.org/10.24432/C5GS39")):
        bundle = scratch / dataset
        if not invoke(f"prepare-{dataset}", [python, "-m", f"{module}.prepare_split", "--dataset", dataset,
            "--manifest", str(manifest), "--license", license_url, "--output", str(bundle)],
            {**environment, "HF_HUB_OFFLINE": "0"}):
            continue
        invoke(dataset, [*benchmark, "--bundle", str(bundle), "--k", "256", "--reuse-model",
            "--skip-numeric", "--checkpoint", str(checkpoints[task]), "--output", str(output / dataset)], offline)
    receipt["complete"] = all(attempt["status"] == "ok" for attempt in receipt["attempts"])
    save()
    if not receipt["complete"]:
        raise SystemExit("At least one pilot phase failed; inspect portable-run.json and phase logs.")


if __name__ == "__main__":
    main()
