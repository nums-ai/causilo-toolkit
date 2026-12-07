"""Reproducible regression pilot through Predictor; not the Core2K gate.

Use --bundle for an approved held-out split directory containing train.csv,
test.csv and metadata.json. Each CSV contains a target column. Metadata must
name dataset, revision, split_id, partition, and license. No split is generated
from a supplied bundle. --smoke uses independently generated data only.
"""

import argparse
import hashlib
import json
import os
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from tfm_toolkit import Predictor
from tfm_toolkit.backends import Causilo
from . import FixedContext, LeafContext, MixedFeatureContext, NearestContext
from .example import ContextMean


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_split(args):
    if args.smoke:
        rng = np.random.default_rng(args.seed)
        def table(n):
            x = rng.uniform(-2, 2, (n, 3))
            return pd.DataFrame({"x0": x[:, 0], "x1": x[:, 1], "x2": x[:, 2],
                                 "target": x[:, 0] ** 2 + x[:, 1] + .05 * rng.normal(size=n)})
        return table(args.pool_rows), table(args.queries), {
            "dataset": "generated-local-regression", "revision": "generator-v1",
            "split_id": f"seed-{args.seed}", "partition": "independent-generated",
            "license": "repository-generated", "official_gate_eligible": False}
    root = Path(args.bundle)
    metadata = json.loads((root / "metadata.json").read_text())
    for field in ("dataset", "revision", "split_id", "partition", "license"):
        if not metadata.get(field):
            raise ValueError(f"Split metadata lacks {field}.")
    metadata["file_sha256"] = {p: digest(root / p) for p in ("train.csv", "test.csv", "metadata.json")}
    metadata["official_gate_eligible"] = False  # Requires manifest verification by full-suite runner.
    return pd.read_csv(root / "train.csv"), pd.read_csv(root / "test.csv"), metadata


def synchronize(device):
    if device.startswith("cuda"):
        import torch
        torch.cuda.synchronize(torch.device(device))


def run(args):
    train, test, metadata = load_split(args)
    y_train, y_test = train.pop(args.target), test.pop(args.target)
    if len(test) < 30 or len(train) < 2:
        raise ValueError("At least 30 held-out queries and two training rows are required.")
    if args.k > len(train):
        raise ValueError("Pilot requires k <= pool rows for NearestContext comparison.")
    if not np.isfinite(y_train).all() or not np.isfinite(y_test).all():
        raise ValueError("Regression labels must be finite.")
    backend = (ContextMean() if args.backend == "demo" else
               Causilo("regression", device=args.device, model_version="1.5",
                       mode=args.model_mode, random_state=args.seed, use_kv_cache=True,
                       checkpoint_path=args.checkpoint,
                       reuse_model=args.reuse_model))
    policies = {"global": None, "fixed": FixedContext(args.k, seed=args.seed),
                "numeric": NearestContext(args.k), "mixed": MixedFeatureContext(args.k)}
    if args.include_leaf:
        policies["leaf"] = LeafContext(args.k, seed=args.seed, thread_count=1)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    records, predictions = {}, []
    retrieval_checks = {}
    for name, policy in policies.items():
        synchronize(args.device)
        if args.device.startswith("cuda"):
            import torch
            torch.cuda.reset_peak_memory_stats(torch.device(args.device))
        start = perf_counter()
        if name == "fixed":
            rows = list(next(policy.prepare(train, y_train)(test.iloc[:1])))
            predictor = Predictor(backend=backend).fit(train.iloc[rows], y_train.iloc[rows])
        else:
            predictor = Predictor(backend=backend, context_policy=policy).fit(train, y_train)
        synchronize(args.device)
        setup_ms = (perf_counter() - start) * 1000
        if policy is not None:
            select = policy.prepare(train, y_train)
            selected = list(select(test))
            independent = [next(select(test.iloc[i:i + 1])) for i in range(len(test))]
            invariant = selected == independent and selected[::-1] == list(select(test.iloc[::-1]))
            if not invariant:
                raise ValueError(f"{name} retrieval changed with query peers or order.")
            retrieval_checks[name] = {"peer_and_order_independent": True,
                "selected_positions_sha256": hashlib.sha256(json.dumps(selected).encode()).hexdigest()}
        warmup_start = perf_counter()
        predictor.predict(test.iloc[:1])
        synchronize(args.device)
        warmup_ms = (perf_counter() - warmup_start) * 1000
        latencies, values = [], []
        for i in range(len(test)):
            synchronize(args.device)
            start = perf_counter()
            result = predictor.predict(test.iloc[i:i + 1])
            synchronize(args.device)
            latencies.append((perf_counter() - start) * 1000)
            value = float(result.iloc[0])
            if not np.isfinite(value):
                raise ValueError(f"{name} returned nonfinite prediction at query {i}.")
            values.append(value)
            predictions.append({"arm": name, "query_position": i, "target": float(y_test.iloc[i]),
                                "prediction": value, "latency_ms": latencies[-1]})
        batch_times = []
        for i in range(0, len(test), 32):
            synchronize(args.device)
            start = perf_counter()
            batch = predictor.predict(test.iloc[i:i + 32])
            synchronize(args.device)
            batch_times.append((perf_counter() - start) * 1000)
            # Prediction differences may be model-dependent; record rather than hide.
            if not np.allclose(batch.to_numpy(float), values[i:i + 32], rtol=1e-5, atol=1e-7):
                records.setdefault("batch_prediction_difference", []).append(name)
        records[name] = {"rmse": float(np.sqrt(np.mean((np.array(values) - y_test.to_numpy()) ** 2))),
                         "setup_ms": setup_ms, "p95_single_query_ms": float(np.quantile(latencies, .95)),
                         "warmup_ms": warmup_ms,
                         "peak_allocated_bytes": torch.cuda.max_memory_allocated(torch.device(args.device)) if args.device.startswith("cuda") else None,
                         "batch32_ms": batch_times, "requests": len(test),
                         "context_rows": len(train) if policy is None else args.k}
        pd.DataFrame(predictions).to_csv(output / "predictions.csv", index=False)
    # Uniform matched-neighbor control uses exactly the mixed selector's rows.
    selector = MixedFeatureContext(args.k).prepare(train, y_train)
    matched = np.array([y_train.iloc[list(rows)].mean() for rows in selector(test)])
    records["matched_neighbor_knn"] = {"rmse": float(np.sqrt(np.mean((matched - y_test.to_numpy()) ** 2)))}
    for i, value in enumerate(matched):
        predictions.append({"arm": "matched_neighbor_knn", "query_position": i,
                            "target": float(y_test.iloc[i]), "prediction": float(value), "latency_ms": None})
    pd.DataFrame(predictions).to_csv(output / "predictions.csv", index=False)
    versions = {p: version(p) for p in ("numpy", "pandas", "tfm-toolkit")}
    device = {"requested": args.device}
    if args.backend == "causilo":
        import torch
        versions.update({p: version(p) for p in ("causilo", "torch", "scikit-learn")})
        device.update({"name": torch.cuda.get_device_name(torch.device(args.device)) if args.device.startswith("cuda") else platform.processor()})
    repository = Path(__file__).resolve().parents[5]
    result = {"schema_version": 1, "scope": "regression-pilot-not-Core2K-gate", "config": vars(args),
              "split": metadata, "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repository, text=True).strip(),
              "git_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=repository, text=True).strip()),
              "job_id": os.environ.get("SLURM_JOB_ID"), "hostname": platform.node(), "versions": versions,
              "device": device, "results": records}
    result["retrieval_checks"] = retrieval_checks
    result["git_status"] = subprocess.check_output(["git", "status", "--porcelain"], cwd=repository, text=True).splitlines()
    result["tracked_diff_sha256"] = hashlib.sha256(subprocess.check_output(["git", "diff", "HEAD"], cwd=repository)).hexdigest()
    result["checkpoint_sha256"] = digest(Path(args.checkpoint)) if args.checkpoint else None
    if args.checkpoint:
        model_config = Path(args.checkpoint).with_name("config.json")
        result["checkpoint_config_sha256"] = digest(model_config) if model_config.exists() else None
    (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--smoke", action="store_true")
    source.add_argument("--bundle")
    parser.add_argument("--backend", choices=("demo", "causilo"), default="causilo")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--reuse-model", action="store_true", help="Reuse resident Causilo weights across context refits")
    parser.add_argument("--checkpoint", help="Explicit approved regression checkpoint file; hash recorded")
    parser.add_argument("--include-leaf", action="store_true", help="Also measure the pinned CatBoost leaf selector")
    parser.add_argument("--model-mode", choices=("light", "default"), default="light")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--k", type=int, default=64)
    parser.add_argument("--pool-rows", type=int, default=512)
    parser.add_argument("--queries", type=int, default=32)
    parser.add_argument("--target", default="target")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.queries < 30 or args.k < 1:
        parser.error("Use at least 30 queries and a positive k.")
    run(args)


if __name__ == "__main__":
    main()
