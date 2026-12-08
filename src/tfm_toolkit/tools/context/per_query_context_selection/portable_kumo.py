"""Bounded, private Kumo v1.0.1 small GPU pilot; no adoption claim.

Run with registered controller Python -I. Downloads only checksum-pinned public
OpenMDW-1.1 weights into allocated scratch; never modifies the shared image.
"""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

# Direct-file launch under -I deliberately has no sibling import path.
import importlib.util
_spec = importlib.util.spec_from_file_location("portable_runtime", Path(__file__).with_name("portable_smoke.py"))
runtime = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(runtime)

SDK = ("https://files.pythonhosted.org/packages/be/d3/3cb8754bae8b7b49a519725eb00a6bad72287f6f38c9a4ac03fc58f55db0/structured_data_models-0.3.0-py3-none-any.whl",
       "f7e397fd312be980dfcd4a6c7b30bd99ab588171e1f0b0bd4c7d74b5645e291c")
REVISION = "3c3e10bbdb590ace29e7026847f92db3c603096d"
WEIGHTS = {"regression": ("regressor.pt", "fc672f536501d64356036050ac2acea7e46927f7b9ad38366abe048f88e7d423"),
           "binary": ("classifier.pt", "1ff91f484e19021aaf7d9eff6cc07e6d95a60b4aaad473e83e2ab2c3bfd2b617")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code-revision", required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", args.code_revision):
        parser.error("Expected frozen 40-character source commit")
    workspace = Path(__file__).resolve().parents[5]
    output = Path(os.environ.get("NUMS_RESULT_DIR", "/results"))
    output.mkdir(parents=True, exist_ok=True)
    scratch = Path(os.environ.get("TMPDIR", "/tmp")) / "context-kumo-pilot"
    scratch.mkdir(parents=True, exist_ok=False)
    registry = json.loads(Path("/opt/tabular-eval/runtime/registry.json").read_text())
    python = registry.get("beyondarena", registry.get("tabarena"))["python"]
    overlay = scratch / "sdk"
    wheel = scratch / "structured_data_models-0.3.0-py3-none-any.whl"
    runtime.download(*[SDK[0], wheel, SDK[1]])
    environment = {**os.environ, "PYTHONPATH": f"{overlay}{os.pathsep}{workspace / 'src'}",
        "OMP_NUM_THREADS": "6", "OPENBLAS_NUM_THREADS": "1", "HF_HOME": str(scratch / "hf"),
        "HF_HUB_OFFLINE": "1"}
    receipt = {"source_commit": args.code_revision, "model_revision": REVISION,
        "sdk_sha256": SDK[1], "scope": "generated-pilot-not-Core2K-gate", "attempts": []}

    def save():
        (output / "portable-kumo.json").write_text(json.dumps(receipt, indent=2) + "\n")

    def invoke(name, command):
        attempt = {"name": name, "command": command}
        receipt["attempts"].append(attempt)
        save()
        start = time.monotonic()
        with (output / f"{name}.log").open("x") as log:
            try:
                result = subprocess.run(command, env=environment, cwd=workspace,
                    stdout=log, stderr=subprocess.STDOUT, timeout=600)
                attempt.update(exit_code=result.returncode, status="ok" if result.returncode == 0 else "failed")
            except subprocess.TimeoutExpired:
                attempt.update(exit_code=None, status="timeout")
        attempt["seconds"] = time.monotonic() - start
        save()
        print(json.dumps(attempt), flush=True)
        return attempt["status"] == "ok"

    if not invoke("setup", ["/usr/local/bin/uv", "pip", "install", "--python", python,
        "--target", str(overlay), "--no-deps", str(wheel)]):
        sys.exit("Private SDK setup failed")
    # Fail fast with the actual import error before transferring weights.
    if not invoke("imports", [python, "-c", "import sdm, torch, pyarrow; print(torch.__version__, pyarrow.__version__)"]):
        sys.exit("SDK dependency import failed")
    for task, (filename, checksum) in WEIGHTS.items():
        path = scratch / filename
        runtime.download(f"https://huggingface.co/nvidia/Kumo-Tabular/resolve/{REVISION}/small/{filename}",
                         path, checksum, max_bytes=120 * 1024 * 1024)
        receipt.setdefault("checkpoints", {})[task] = {"sha256": checksum, "bytes": path.stat().st_size}
        save()
        if not invoke(task, [python, "-u", "-m", "tfm_toolkit.tools.context.per_query_context_selection.gpu_benchmark",
            "--smoke", "--backend", "kumo", "--task", task, "--device", "cuda", "--reuse-model",
            "--pool-rows", "128", "--k", "64", "--queries", "32", "--skip-numeric",
            "--checkpoint", str(path), "--checkpoint-sha256", checksum,
            "--code-revision", args.code_revision, "--output", str(output / task)]):
            sys.exit(f"Kumo {task} model phase failed")
    receipt["complete"] = True
    save()


if __name__ == "__main__":
    main()
