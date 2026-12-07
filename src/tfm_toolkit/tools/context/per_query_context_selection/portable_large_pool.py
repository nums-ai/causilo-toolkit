"""One source-verified official large-pool Causilo case for NUMS Pool.

This is a long single-GPU measurement, not the full 142/2000 acceptance run.
The caller supplies the reviewed dataset license and frozen source commit.
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import time

_spec = importlib.util.spec_from_file_location("portable_runtime", Path(__file__).with_name("portable_smoke.py"))
runtime = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(runtime)
CATBOOST = ("https://files.pythonhosted.org/packages/15/6c/08eabe522ac5cefc605ef81f273d77602130739ec7bcdc0ef192aa0a1f07/catboost-1.2.10-cp312-cp312-manylinux2014_x86_64.whl",
            "b28f763776e62f50da90dddf73b36399583295032667a7e46fc5c1f2593eb80f")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code-revision", required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--dataset")
    source.add_argument("--smoke", action="store_true")
    parser.add_argument("--license")
    parser.add_argument("--benchmark-timeout", type=int, default=42000)
    parser.add_argument("--repeat", type=int, default=0)
    parser.add_argument("--fold", type=int, default=0)
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", args.code_revision):
        parser.error("Expected frozen 40-character source commit")
    if not 1 <= args.benchmark_timeout <= 42000:
        parser.error("Benchmark timeout must be within 1..42000 seconds")
    if args.dataset and not args.license:
        parser.error("An official dataset requires its reviewed license URL")
    workspace = Path(__file__).resolve().parents[5]
    output = Path(os.environ.get("NUMS_RESULT_DIR", os.environ.get("RESULT_DIR", "/results")))
    output.mkdir(parents=True, exist_ok=True)
    scratch = Path(os.environ.get("TMPDIR", "/tmp")) / "context-large-pool"
    scratch.mkdir(parents=True, exist_ok=False)
    registry = json.loads(Path("/opt/tabular-eval/runtime/registry.json").read_text())
    python = registry.get("beyondarena", registry.get("tabarena"))["python"]
    overlay = scratch / "sdk"
    env = {**os.environ, "PYTHONPATH": f"{overlay}{os.pathsep}{workspace / 'src'}",
        "OMP_NUM_THREADS": "6", "OPENBLAS_NUM_THREADS": "1", "HF_HOME": str(scratch / "hf"),
        "DATA_FOUNDRY_CACHE": str(scratch / "data-foundry")}
    receipt = {"source_commit": args.code_revision, "dataset": args.dataset,
        "reviewed_license": args.license, "scope": "generated-large-pool-diagnostic" if args.smoke else "one-official-large-pool-case-not-full-gate", "attempts": []}

    def save():
        (output / "portable-large-pool.json").write_text(json.dumps(receipt, indent=2) + "\n")

    def invoke(name, command, timeout):
        attempt = {"name": name, "command": command, "timeout_seconds": timeout}
        receipt["attempts"].append(attempt)
        save()
        start = time.monotonic()
        with (output / f"{name}.log").open("x") as log:
            try:
                process = subprocess.run(command, env=env, cwd=workspace, stdout=log,
                    stderr=subprocess.STDOUT, timeout=timeout)
                attempt.update(exit_code=process.returncode, status="ok" if process.returncode == 0 else "failed")
            except subprocess.TimeoutExpired:
                attempt.update(exit_code=None, status="timeout")
        attempt["seconds"] = time.monotonic() - start
        save()
        print(json.dumps(attempt), flush=True)
        if attempt["status"] != "ok":
            raise SystemExit(f"{name} failed; retained phase log and receipt")

    wheels = []
    for name, (url, checksum) in runtime.WHEELS.items():
        path = scratch / name
        runtime.download(url, path, checksum)
        wheels.append(str(path))
    catboost = scratch / "catboost-1.2.10-cp312-cp312-manylinux2014_x86_64.whl"
    runtime.download(CATBOOST[0], catboost, CATBOOST[1], max_bytes=110 * 1024 * 1024)
    invoke("setup", ["/usr/local/bin/uv", "pip", "install", "--python", python,
        "--target", str(overlay), "--no-deps", *wheels, str(catboost), "psutil==7.2.2"], 600)
    invoke("imports", [python, "-c", "import causilo, catboost, data_foundry, torch; print(catboost.__version__, torch.__version__)"], 120)
    module = "tfm_toolkit.tools.context.per_query_context_selection"
    if args.smoke:
        task = "regression"
        source_args = ["--smoke", "--pool-rows", "8192", "--queries", "32"]
        metadata = None
    else:
        manifest = scratch / "split-results.csv"
        runtime.download(runtime.MANIFEST_URL, manifest, runtime.MANIFEST_SHA256)
        bundle = scratch / "bundle"
        invoke("prepare-split", [python, "-m", f"{module}.prepare_split", "--dataset", args.dataset,
            "--repeat", str(args.repeat), "--fold", str(args.fold), "--license", args.license,
            "--manifest", str(manifest), "--output", str(bundle)], 600)
        metadata = json.loads((bundle / "metadata.json").read_text())
        if len(metadata["train_positions"]) < 8192:
            raise SystemExit("Official source pool is below the primary large-pool threshold")
        if len(metadata["train_positions"]) > 200000:
            raise SystemExit("Requires distinct full-source and matched-global source comparisons; not implemented here")
        task = "regression" if metadata["task_type"] == "regression" else "classification"
        source_args = ["--bundle", str(bundle), "--select-baseline", "--tune-selectors",
                       "--amortized-requests", "1000"]
    expected = runtime.CHECKPOINTS[task]
    checkpoints = [p for p in Path("/inputs/checkpoints/data").rglob("*.safetensors") if runtime.sha256(p) == expected]
    if len(checkpoints) != 1:
        raise SystemExit("Pinned task checkpoint not uniquely present in read-only asset")
    receipt["checkpoint_sha256"] = expected
    if metadata is not None:
        receipt.update(split_id=metadata["split_id"], pool_rows=len(metadata["train_positions"]),
                       test_rows=len(metadata["test_positions"]))
    save()
    env["HF_HUB_OFFLINE"] = "1"
    invoke("benchmark", [python, "-u", "-m", f"{module}.gpu_benchmark", *source_args,
        "--backend", "causilo", "--device", "cuda", "--code-revision", args.code_revision,
        "--checkpoint", str(checkpoints[0]), "--checkpoint-sha256", expected,
        "--k", "1024", "--reuse-model", "--skip-numeric", "--include-leaf", "--include-hybrid",
        "--include-bank", "--bank-size", "8", "--bank-global-fraction", "0.5", "--candidate-arm", "bank",
        "--output", str(output / "benchmark")], 600 if args.smoke else args.benchmark_timeout)
    receipt["complete"] = True
    save()


if __name__ == "__main__":
    main()
