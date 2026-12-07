"""Orchestrate one GIFT-Eval model arm and retain its forecasts for CPU scoring."""

import argparse
import hashlib
from importlib.metadata import distribution, version
import json
import os
from pathlib import Path
import platform
import subprocess
from time import perf_counter
from urllib.parse import unquote, urlparse

import numpy as np

from . import provider_arms
from .benchmark import Reduction, QUANTILES, timing_summary

CAUSILO_VERSION = "1.5.1"
CAUSILO_CODE_REVISION = "9507adc1a700b8f39a80355f7e18be3eb232b85c"
CAUSILO_REVISION = "4ca2275bae85014a19422e8c18fcf8f24c5c14e1"
CAUSILO_SHA256 = "0f4e40f1ca671dd5d85cbb159e7e638606274f02bc73cdf861265a10fedbf3be"
ARMS = ("causilo", "kumo", "tabpfn", "tabpfn-ts")


def _causilo_code_revision():
    direct = json.loads(distribution("causilo").read_text("direct_url.json") or "{}")
    installed = direct.get("vcs_info", {}).get("commit_id")
    if installed:
        return installed
    url = urlparse(direct.get("url", ""))
    if direct.get("dir_info", {}).get("editable") and url.scheme == "file":
        directory = unquote(url.path)
        return subprocess.check_output(["git", "-C", directory, "rev-parse", "HEAD"], text=True).strip()
    raise RuntimeError(
        "Install Causilo from the recorded Git revision so code provenance can be verified: "
        f"git+https://github.com/nums-ai/causilo.git@{CAUSILO_CODE_REVISION}"
    )


def arm_factory(args):
    """Verify model identity outside the timed pipeline."""
    if args.arm == "causilo":
        from causilo.model_selection import MODEL_SOURCES, checkpoint_files

        if version("causilo") != CAUSILO_VERSION:
            raise RuntimeError(f"Expected causilo=={CAUSILO_VERSION}")
        code_revision = _causilo_code_revision()
        if code_revision != args.causilo_code_revision:
            raise RuntimeError(f"Causilo code revision {code_revision} differs from {args.causilo_code_revision}")
        source = MODEL_SOURCES["1.5", "regression"]
        if source.revision != CAUSILO_REVISION:
            raise RuntimeError("Unexpected Causilo regression model revision")
        files = {path.name: path for path in checkpoint_files(source)}
        if not {"model.safetensors", "config.json"}.issubset(files):
            raise RuntimeError(
                "Stage the official Causilo regression checkpoint in the Hugging Face cache "
                f"before benchmarking: nums-ai/causilo-1.5 at {CAUSILO_REVISION}, regressor/."
            )
        weights = files["model.safetensors"]
        digest = hashlib.sha256()
        with weights.open("rb") as file:
            for chunk in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != CAUSILO_SHA256:
            raise RuntimeError("Unexpected Causilo regression checkpoint SHA-256")
        make_backend = lambda: provider_arms.CausiloBackend(
            weights, device=args.device, seed=args.seed, reuse_weights=args.reuse,
        )
        identity = {
            "package_version": CAUSILO_VERSION, "code_revision": code_revision,
            "revision": CAUSILO_REVISION, "sha256": CAUSILO_SHA256,
            "scipy": version("scipy"), "scikit_learn": version("scikit-learn"),
        }
    elif args.arm == "kumo":
        provider_arms.kumo_checkpoint()
        make_backend = lambda: provider_arms.KumoTabularBackend(device=args.device, seed=args.seed)
        identity = {"code_revision": provider_arms.KUMO_CODE_REVISION,
                    "revision": provider_arms.KUMO_CHECKPOINT_REVISION,
                    "sha256": provider_arms.KUMO_CHECKPOINT_SHA256}
    else:
        if args.tabpfn_checkpoint is None:
            raise ValueError("--tabpfn-checkpoint is required for TabPFN and TabPFN-TS")
        weights = provider_arms.tabpfn_checkpoint(args.tabpfn_checkpoint)
        identity = {"package_version": provider_arms.TABPFN_VERSION,
                    "sha256": provider_arms.TABPFN_CHECKPOINT_SHA256}
        if args.arm == "tabpfn-ts":
            identity["pipeline_revision"] = provider_arms.TABPFN_TS_REVISION
            return lambda: provider_arms.TabPFNTimeSeries(weights, device=args.device, seed=args.seed), identity
        make_backend = lambda: provider_arms.TabPFNBackend(weights, device=args.device, seed=args.seed)
    return lambda: Reduction(
        make_backend(), reuse=args.reuse, rows_per_horizon=args.rows_per_horizon,
    ), identity


def run_group(route, batches, *, repeats, sync):
    """Return independent replay blocks plus first-pass predictions and keys."""
    timings, predictions = [], []
    for repeat in range(repeats):
        route.reset()
        block = []
        for batch in batches:
            started = perf_counter()
            forecasts = route.forecast(batch)
            sync()
            block.append(perf_counter() - started)
            if repeat == 0:
                predictions.extend(forecasts)
        timings.append(block)
    return timings, predictions


def _cpu_model():
    info = Path("/proc/cpuinfo")
    if info.is_file():
        for line in info.read_text().splitlines():
            key, _, value = line.partition(":")
            if key.strip() == "model name":
                return value.strip()
    return platform.processor() or platform.machine()


def runtime_metadata(args, identity):
    import torch

    revision = os.environ.get("TFM_COMMIT")
    if not revision:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, cwd=Path(__file__).resolve().parent,
        ).strip()
    reuse_kind = "none"
    if args.reuse:
        reuse_kind = "toolkit_lag_and_calendar"
        if args.arm == "causilo":
            reuse_kind += "+resident_model_weights"
    return {
        "arm": args.arm, "reuse": args.reuse, "reuse_kind": reuse_kind,
        "device": torch.cuda.get_device_name() if args.device == "cuda" else platform.processor(),
        "device_type": args.device, "cpu_model": _cpu_model(), "python": platform.python_version(),
        "pandas": version("pandas"), "numpy": version("numpy"), "torch": torch.__version__,
        "cuda": torch.version.cuda, "threads": torch.get_num_threads(),
        "seed": args.seed, "commit": revision, "job_id": os.getenv("SLURM_JOB_ID"),
        "model": identity, "batch_size": args.batch_size, "repeats": args.repeats,
        "data_revision": args.data_revision, "rows_per_horizon": args.rows_per_horizon,
        "quantiles": list(QUANTILES), "warmup": "one_full_replay_before_timed_repeats",
        "group_shard_index": args.group_shard_index, "group_shard_count": args.group_shard_count,
    }


def _arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gift-repo", required=True, type=Path, help="Pinned GIFT-Eval source checkout")
    parser.add_argument("--data-root", required=True, type=Path, help="Prepared Hugging Face save_to_disk root")
    parser.add_argument("--data-revision", required=True, help="Full revision of the dataset snapshot")
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--tabpfn-checkpoint", type=Path)
    parser.add_argument("--causilo-code-revision", default=CAUSILO_CODE_REVISION)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--reuse", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--rows-per-horizon", type=int, default=4)
    parser.add_argument("--configuration", action="append", help="Optional pilot configuration or shard")
    parser.add_argument("--group-shard-index", type=int, default=0, help="Zero-based shard index")
    parser.add_argument("--group-shard-count", type=int, default=1, help="Shard count within each configuration")
    parser.add_argument("--output", required=True, type=Path, help="Private run directory")
    args = parser.parse_args()
    if min(args.repeats, args.rows_per_horizon, args.batch_size) < 1:
        parser.error("batch size, repeats and context rows must be positive")
    if not 0 <= args.group_shard_index < args.group_shard_count:
        parser.error("Group shard index must be between zero and group shard count minus one")
    if args.arm == "tabpfn-ts" and args.reuse:
        parser.error("TabPFN-TS is a separate, unmodified specialist arm")
    return args


def _write_json(path, data):
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def run_configuration(route, groups, *, args, sync, output, group_shard=(0, 1)):
    """Replay fixed series groups in official origin order and stream forecasts."""
    times, group_indices = [], []
    shard_index, shard_count = group_shard
    total_groups = 0
    initial_batch = None
    warmup_seconds = 0.0
    file = output / "forecasts.jsonl"
    temporary = file.with_suffix(".partial")
    with temporary.open("w") as stream:
        for group_index, batches in enumerate(groups):
            total_groups += 1
            if group_index % shard_count != shard_index:
                continue
            group_indices.append(group_index)
            route.reset()
            for batch in batches:
                started = perf_counter()
                route.forecast(batch)
                sync()
                elapsed = perf_counter() - started
                warmup_seconds += elapsed
                if initial_batch is None:
                    initial_batch = elapsed
            group_times, predictions = run_group(route, batches, repeats=args.repeats, sync=sync)
            times.extend(group_times)
            for keys, quantiles in predictions:
                record = {
                    "series_id": str(keys.series_id.iloc[0]),
                    "origin": keys.origin.iloc[0].isoformat(),
                    "timestamps": [value.isoformat() for value in keys.timestamp],
                    "quantiles": quantiles.tolist(),
                }
                stream.write(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")
    if not total_groups:
        raise ValueError("No batches were loaded for this configuration")
    temporary.replace(file)
    summary = timing_summary([elapsed for block in times for elapsed in block]) if times else {"samples": 0}
    return {
        "first_batch_seconds": initial_batch,
        "untimed_warmup_seconds": warmup_seconds,
        **summary, "group_indices": group_indices, "total_groups": total_groups,
        "warm_blocks_seconds": times,
    }


def run(configs, load_groups, args):
    """Run an arm over manifest records with a dataset-specific batch loader."""
    import torch

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("This arm requires a CUDA worker allocation")
    sync = torch.cuda.synchronize if args.device == "cuda" else lambda: None
    torch.manual_seed(args.seed)
    factory, identity = arm_factory(args)
    args.output.mkdir(parents=True, exist_ok=False)
    metadata = runtime_metadata(args, identity)
    started = perf_counter()
    route = factory()
    sync()
    metadata["initialization_seconds"] = perf_counter() - started
    _write_json(args.output / "run.json", metadata)
    coverage = {}
    for config_name in configs:
        destination = args.output / config_name.replace("/", "__")
        destination.mkdir()
        try:
            split, plan, groups = load_groups(config_name, args.batch_size)
            results = run_configuration(
                route, groups, args=args, sync=sync, output=destination,
                group_shard=(args.group_shard_index, args.group_shard_count),
            )
            results.update(split_sha256=split, batch_plan_sha256=plan)
            _write_json(destination / "timing.json", results)
            coverage[config_name] = {"state": "predicted"}
        except (ValueError, OSError, RuntimeError) as exc:
            coverage[config_name] = {"state": "failed", "error": str(exc)}
            route.reset()
        _write_json(args.output / "coverage.json", coverage)
    return all(entry["state"] == "predicted" for entry in coverage.values())


def main():
    from .gift_eval import DATA_REVISION, group_loader, manifest

    args = _arguments()
    if args.data_revision != DATA_REVISION:
        raise ValueError(f"Expected the pinned GIFT-Eval data snapshot {DATA_REVISION}")
    args.gift_repo = args.gift_repo.resolve()
    names = manifest(args.gift_repo)
    configs = args.configuration or names
    if len(set(configs)) != len(configs) or not set(configs).issubset(names):
        raise ValueError("Select unique configurations from the official manifest")
    if not run(configs, group_loader(args.gift_repo, args.data_root.resolve()), args):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
