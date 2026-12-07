"""Pinned private TabDPT reference GPU smoke in the registered runtime.

Generated smoke or source-verified official bundles. Checkpoints stay in scratch;
saved predictions are replayed on CPU before any case is recorded complete.
"""
import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import subprocess
import time

_spec = importlib.util.spec_from_file_location("portable_runtime", Path(__file__).with_name("portable_smoke.py"))
runtime = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(runtime)

SDK = ("https://files.pythonhosted.org/packages/8c/6c/bc43e2efe11cf2e2cbb7d4683eaf6ab334d3bdbbf252b7d56f4fe00b5a75/tabdpt-1.3.2-py3-none-any.whl",
       "e40d1dd5574be8e97b862e71acd66dd3bf4db6122bc60dd408b8dba419ad051e")
REVISION = "a5ca6e01c0fa09ec68c73e958e5199d1932abb3a"
CHECKSUM = "97dc3b60bfad6b42ec1a07b7e121d86b0fc7c9fd67c8d2eaac3d815da197eacb"
FILENAME = "tabdpt1_3.safetensors"


def verify_official_timing(root, test_rows):
    import csv
    with (Path(root) / "amortization-requests.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 1000:
        raise ValueError("Official external reference needs exactly 1000 actual requests")
    for request, row in enumerate(rows):
        if (row["arm"] != "external_tabdpt" or int(row["request_position"]) != request
                or int(row["query_position"]) != request % test_rows
                or not math.isfinite(float(row["latency_ms"])) or float(row["latency_ms"]) <= 0):
            raise ValueError("Official amortization request identity/latency is invalid")
    result = json.loads((Path(root) / "result.json").read_text())
    if len(result["batch32_sampling"]["positions"]) != 10 or any(
            len(positions) != 32 for positions in result["batch32_sampling"]["positions"]):
        raise ValueError("Official external reference needs ten full batch32 timing samples")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code-revision", required=True)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--smoke", action="store_true", help="Default: generated operability cases")
    source.add_argument("--dataset", help="Pinned DataFoundry official dataset name")
    parser.add_argument("--license", help="Reviewed dataset license URL")
    parser.add_argument("--repeat", type=int, default=0)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--budgets", nargs="+", type=int, choices=(256, 512, 1024))
    parser.add_argument("--benchmark-timeout", type=int, default=600)
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", args.code_revision):
        parser.error("Expected frozen 40-character source commit")
    if args.dataset and not args.license:
        parser.error("Official input requires a reviewed license URL")
    if args.budgets and not args.dataset:
        parser.error("Explicit budgets apply to official bundles; smoke cases are fixed")
    if args.budgets and len(set(args.budgets)) != len(args.budgets):
        parser.error("Budgets must not repeat")
    if not 1 <= args.benchmark_timeout <= 84000:
        parser.error("Benchmark timeout must be within 1..84000 seconds")
    workspace = Path(__file__).resolve().parents[5]
    output = Path(os.environ.get("NUMS_RESULT_DIR", os.environ.get("RESULT_DIR", "/results")))
    output.mkdir(parents=True, exist_ok=True)
    scratch = Path(os.environ.get("TMPDIR", "/tmp")) / "context-tabdpt-smoke"
    scratch.mkdir(parents=True, exist_ok=False)
    registry = json.loads(Path("/opt/tabular-eval/runtime/registry.json").read_text())
    python = registry.get("beyondarena", registry.get("tabarena"))["python"]
    overlay = scratch / "sdk"
    env = {**os.environ, "PYTHONPATH": f"{overlay}{os.pathsep}{workspace / 'src'}",
        "OMP_NUM_THREADS": "6", "MKL_NUM_THREADS": "6", "OPENBLAS_NUM_THREADS": "1",
        "HF_HOME": str(scratch / "hf"), "HF_HUB_OFFLINE": "0" if args.dataset else "1",
        "DATA_FOUNDRY_CACHE": str(scratch / "data-foundry")}
    lock = Path(__file__).with_name("tabdpt-overlay.lock")
    receipt = {"source_commit": args.code_revision, "sdk_sha256": SDK[1],
        "model_revision": REVISION, "checkpoint_sha256": CHECKSUM,
        "scope": "one-official-external-reference-split-not-full-gate" if args.dataset else "generated-external-reference-smoke-not-Core2K-gate",
        "dataset": args.dataset, "reviewed_license": args.license,
        "dependency_lock_sha256": runtime.sha256(lock), "attempts": [], "cases": {}}

    def save():
        (output / "portable-tabdpt.json").write_text(json.dumps(receipt, indent=2) + "\n")

    def invoke(name, command, timeout=180):
        attempt = {"name": name, "command": command, "timeout_seconds": timeout}
        receipt["attempts"].append(attempt)
        save()
        started = time.monotonic()
        with (output / f"{name}.log").open("x") as log:
            try:
                result = subprocess.run(command, cwd=workspace, env=env,
                    stdout=log, stderr=subprocess.STDOUT, timeout=timeout)
                attempt.update(exit_code=result.returncode, status="ok" if result.returncode == 0 else "failed")
            except subprocess.TimeoutExpired:
                attempt.update(exit_code=None, status="timeout")
        attempt["seconds"] = time.monotonic() - started
        save()
        print(json.dumps(attempt), flush=True)
        if attempt["status"] != "ok":
            raise SystemExit(f"{name} failed; inspect retained log")

    wheel = scratch / "tabdpt-1.3.2-py3-none-any.whl"
    runtime.download(SDK[0], wheel, SDK[1])
    invoke("sdk-setup", ["/usr/local/bin/uv", "pip", "install", "--python", python,
        "--target", str(overlay), "--no-deps", str(wheel)])
    # NumPy, packaging and PyYAML are supplied by the immutable registered image.
    # All overlaid dependencies, including the pure-Python ANTLR source, are hashed.
    invoke("dependencies", ["/usr/local/bin/uv", "pip", "install", "--python", python,
        "--target", str(overlay), "--no-deps", "--require-hashes", "-r", str(lock)])
    invoke("imports", [python, "-c", "import importlib.metadata as m,json; "
        "names=('tabdpt','faiss-cpu','omegaconf','antlr4-python3-runtime','huggingface-hub','numpy','packaging','pyyaml','torch'); "
        "print(json.dumps({p:m.version(p) for p in names}),flush=True); "
        "import tabdpt,faiss,omegaconf,torch; print(torch.cuda.get_device_name(0),flush=True)"])
    invoke("cpu-contracts", [python, "-m", "unittest", "discover",
        "-s", str(workspace / "tests")], timeout=120)
    checkpoint = scratch / FILENAME
    runtime.download(f"https://huggingface.co/Layer6/TabDPT/resolve/{REVISION}/{FILENAME}",
                     checkpoint, CHECKSUM, max_bytes=260 * 1024 * 1024)
    receipt["checkpoint_bytes"] = checkpoint.stat().st_size
    module = "tfm_toolkit.tools.context.per_query_context_selection"
    metadata = None
    if args.dataset:
        name, (url, checksum) = next((name, pair) for name, pair in runtime.WHEELS.items()
                                     if name.startswith("data_foundry-"))
        data_wheel = scratch / name
        runtime.download(url, data_wheel, checksum)
        invoke("data-sdk", ["/usr/local/bin/uv", "pip", "install", "--python", python,
            "--target", str(overlay), "--no-deps", str(data_wheel)])
        receipt["data_sdk_sha256"] = checksum
        manifest = scratch / "split-results.csv"
        runtime.download(runtime.MANIFEST_URL, manifest, runtime.MANIFEST_SHA256)
        bundle = scratch / "bundle"
        invoke("prepare-split", [python, "-m", f"{module}.prepare_split",
            "--dataset", args.dataset, "--repeat", str(args.repeat), "--fold", str(args.fold),
            "--license", args.license, "--manifest", str(manifest),
            "--inner-max-validation-rows", "32", "--output", str(bundle)], timeout=600)
        metadata = json.loads((bundle / "metadata.json").read_text())
        if not metadata.get("official_manifest_hash_verified"):
            raise SystemExit("Official source split proof is missing")
        receipt["split"] = {key: metadata[key] for key in ("dataset", "revision", "split_id",
            "partition", "train_row_sha256", "test_row_sha256", "official_manifest_sha256")}
        receipt["split"].update(train_rows=len(metadata["train_positions"]),
                               test_rows=len(metadata["test_positions"]))
        source_args = ["--bundle", str(bundle)]
        timing_args = ["--batch32-batches", "10", "--amortized-requests", "1000"]
        cases = [(metadata["task_type"], k) for k in (args.budgets or (256, 512, 1024))]
    else:
        source_args = ["--smoke", "--pool-rows", "2048", "--queries", "32"]
        timing_args = ["--batch32-batches", "1", "--amortized-requests", "0"]
        cases = [("regression", 256), ("regression", 512), ("regression", 1024),
                 ("binary", 1024), ("multiclass", 1024)]
    env["HF_HUB_OFFLINE"] = "1"
    save()
    for task, k in cases:
        case = f"{task}-k{k}"
        root = output / case
        invoke(case, [python, "-u", "-m",
            "tfm_toolkit.tools.context.per_query_context_selection.external_benchmark",
            *source_args, "--task", task,
            "--k", str(k), "--device", "cuda", "--no-compile", "--flash",
            "--checkpoint", str(checkpoint), "--checkpoint-sha256", CHECKSUM,
            "--code-revision", args.code_revision, *timing_args, "--output", str(root)],
            timeout=args.benchmark_timeout)
        invoke(case + "-cpu-replay", [python, "-m",
            "tfm_toolkit.tools.context.per_query_context_selection.rescore_pilot",
            str(root / "predictions.csv"), "--output", str(root / "cpu-rescore.json")])
        result = json.loads((root / "result.json").read_text())
        replay = json.loads((root / "cpu-rescore.json").read_text())["scores"]["external_tabdpt"]
        measured = result["results"]["external_tabdpt"]
        expected_rows = len(metadata["test_positions"]) if metadata else 32
        if replay["queries"] != expected_rows or measured["requests"] != expected_rows:
            raise SystemExit("Incomplete source query coverage")
        if replay["timing_requests"] < 30 or measured["timing_requests"] != replay["timing_requests"]:
            raise SystemExit("Incomplete latency sample coverage")
        if metadata:
            for key in ("split_id", "train_row_sha256", "test_row_sha256", "official_manifest_sha256"):
                if result["split"].get(key) != metadata[key]:
                    raise SystemExit("Measured split differs from source-verified partition")
            verify_official_timing(root, expected_rows)
        for field in ("error", "p95_single_query_ms"):
            if not math.isclose(replay[field], measured[field], rel_tol=1e-10, abs_tol=1e-9):
                raise SystemExit("External reference CPU replay differs from measurement")
        receipt["cases"][case] = {"complete": True, "cpu_replay_verified": True,
            "artifact_sha256": {p.name: runtime.sha256(p) for p in root.iterdir() if p.is_file()}}
        save()
    receipt["complete"] = True
    save()


if __name__ == "__main__":
    main()
