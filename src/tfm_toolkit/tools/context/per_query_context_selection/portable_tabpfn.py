"""Bounded, private TabPFN 3.5 GPU pilot; no adoption claim.

Run with registered controller Python -I. Downloads only checksum-pinned public
noncommercial-research weights into allocated scratch; never modifies the shared image.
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

SDK = ("https://files.pythonhosted.org/packages/d3/3e/0d9aa989798922c8a37ab718015940928042c9d59adc6f1f5afbd7c7c51a/tabpfn-10.3.0-py3-none-any.whl",
       "dc49b759919214c3db55dfc4c4f6b13b475bbff7a45f52f3003eae4054fcef22")
REVISION = "06bf2ba35c80a92a3b9abb436b99cf49e7a0365e"
FILENAME = "tabpfn-v3.5-20260909.safetensors"
CHECKSUM = "ece4d67eadfea42eb0e610df5189bea60cb7f31073d81e9c7a019b76eacf0be3"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code-revision", required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", args.code_revision):
        parser.error("Expected frozen 40-character source commit")
    workspace = Path(__file__).resolve().parents[5]
    output = Path(os.environ.get("NUMS_RESULT_DIR", "/results"))
    output.mkdir(parents=True, exist_ok=True)
    scratch = Path(os.environ.get("TMPDIR", "/tmp")) / "context-tabpfn-pilot"
    scratch.mkdir(parents=True, exist_ok=False)
    registry = json.loads(Path("/opt/tabular-eval/runtime/registry.json").read_text())
    python = registry.get("beyondarena", registry.get("tabarena"))["python"]
    overlay = scratch / "sdk"
    wheel = scratch / "tabpfn-10.3.0-py3-none-any.whl"
    runtime.download(*[SDK[0], wheel, SDK[1]])
    environment = {**os.environ, "PYTHONPATH": f"{overlay}{os.pathsep}{workspace / 'src'}",
        "OMP_NUM_THREADS": "6", "OPENBLAS_NUM_THREADS": "1", "HF_HOME": str(scratch / "hf"),
        "HF_HUB_OFFLINE": "1"}
    receipt = {"source_commit": args.code_revision, "model_revision": REVISION,
        "sdk_sha256": SDK[1], "scope": "generated-pilot-not-Core2K-gate", "attempts": []}

    def save():
        (output / "portable-tabpfn.json").write_text(json.dumps(receipt, indent=2) + "\n")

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
    if not invoke("dependency-setup", ["/usr/local/bin/uv", "pip", "install", "--python", python,
        "--target", str(overlay), "--no-deps", "--require-hashes",
        "-r", str(Path(__file__).with_name("tabpfn-overlay.lock"))]):
        sys.exit("Pinned private settings dependencies failed")
    receipt["dependency_lock_sha256"] = runtime.sha256(Path(__file__).with_name("tabpfn-overlay.lock"))
    save()
    # Fail fast with the actual import error before transferring weights.
    if not invoke("imports", [python, "-c", "import importlib.metadata as m; print({p: next((d.version for d in m.distributions() if d.metadata[\"Name\"].lower().replace(\"_\",\"-\")==p), None) for p in (\"pydantic\",\"pydantic-settings\",\"skrub\",\"lightgbm\",\"einops\")}, flush=True); import tabpfn, torch; print(tabpfn.__version__, torch.__version__)"]):
        sys.exit("SDK dependency import failed")
    path = scratch / FILENAME
    runtime.download(f"https://huggingface.co/Prior-Labs/tabpfn_3_5/resolve/{REVISION}/{FILENAME}",
                     path, CHECKSUM, max_bytes=900 * 1024 * 1024)
    receipt["checkpoint"] = {"sha256": CHECKSUM, "bytes": path.stat().st_size}
    save()
    for task in ("regression", "binary"):
        if not invoke(task, [python, "-u", "-m", "tfm_toolkit.tools.context.per_query_context_selection.gpu_benchmark",
            "--smoke", "--backend", "tabpfn", "--task", task, "--device", "cuda", "--reuse-model",
            "--pool-rows", "128", "--k", "64", "--queries", "32", "--skip-numeric",
            "--checkpoint", str(path), "--checkpoint-sha256", CHECKSUM,
            "--code-revision", args.code_revision, "--output", str(output / task)]):
            sys.exit(f"TabPFN {task} model phase failed")
    receipt["complete"] = True
    save()


if __name__ == "__main__":
    main()
