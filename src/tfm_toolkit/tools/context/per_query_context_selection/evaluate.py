"""CPU-only paired dataset-weighted statistics from saved split measurements.

This evaluates numerical gates, not provenance, licensing or protocol compliance.
Missing or failed pairs never yield a passing gate. Baseline errors must come
from the selector chosen on inner validation, never from outer-test selection.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def paired_ratio(frame, numerator, denominator, *, seed=42, bootstraps=10000):
    values = frame[[numerator, denominator]].to_numpy(float)
    if not len(values) or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Paired measurements must be finite, nonnegative, and nonempty.")
    if numerator.endswith("_ms") and (values <= 0).any():
        raise ValueError("Latency measurements must be strictly positive.")
    logs = np.log(np.maximum(values[:, 0], 1e-12) / np.maximum(values[:, 1], 1e-12))
    means = pd.Series(logs, index=frame.dataset).groupby(level=0).mean().to_numpy()
    rng = np.random.default_rng(seed)
    draws = rng.choice(means, size=(bootstraps, len(means)), replace=True).mean(axis=1)
    return {"ratio": float(np.exp(means.mean())),
            "ci95": np.exp(np.quantile(draws, [.025, .975])).tolist(),
            "datasets": len(means), "splits": len(frame),
            "split_wins": int((values[:, 0] < values[:, 1]).sum()),
            "dataset_wins": int((means < 0).sum()),
            "bootstrap_seed": seed, "bootstrap_resamples": bootstraps}


def manifest_partitions(manifest):
    required = {"dataset", "split_id", "train_row_sha256", "test_row_sha256"}
    if not required.issubset(manifest):
        raise ValueError(f"Manifest requires {sorted(required)}.")
    for _, group in manifest.groupby(["dataset", "split_id"]):
        if group.train_row_sha256.nunique() != 1 or group.test_row_sha256.nunique() != 1:
            raise ValueError("Duplicate manifest partition has inconsistent ordered row hashes.")
    partitions = manifest.drop_duplicates(["dataset", "split_id"])
    if partitions.dataset.nunique() != 142 or len(partitions) != 2000:
        raise ValueError("Expected the complete 142-dataset, 2000-split Core2K manifest.")
    return partitions


def evaluate(manifest, measurements):
    partitions = manifest_partitions(manifest)
    keys = ["dataset", "split_id"]
    required = keys + ["backend", "mode", "k", "status", "eligible_rows", "candidate_error",
                       "global_error", "baseline_error", "candidate_p95_ms", "global_p95_ms",
                       "query_requests", "train_row_sha256", "test_row_sha256"]
    missing = set(required) - set(measurements)
    if missing:
        raise ValueError(f"Missing measurement columns: {sorted(missing)}")
    if measurements[["backend", "mode", "k", "status"]].isna().any().any():
        raise ValueError("Every attempt must declare backend, mode, budget and status.")
    if not measurements.k.isin([256, 512, 1024]).all():
        raise ValueError("Official measurements require K=256, 512, or 1024.")
    valid_rows = measurements[measurements.status == "ok"]
    for field in ("eligible_rows", "query_requests"):
        values = valid_rows[field].to_numpy(float)
        if not np.isfinite(values).all() or (values < 1).any() or (values != np.floor(values)).any():
            raise ValueError(f"Successful measurements require positive integer {field}.")
    reports = []
    for (backend, mode, k), rows in measurements.groupby(["backend", "mode", "k"], dropna=False):
        if rows.duplicated(keys).any():
            raise ValueError("Duplicate measured backend/mode/budget partition.")
        paired = partitions[keys + ["train_row_sha256", "test_row_sha256"]].merge(
            rows, on=keys, how="outer", suffixes=("_manifest", ""), indicator=True)
        hashes_match = all((paired[c] == paired[c + "_manifest"]).all()
                           for c in ("train_row_sha256", "test_row_sha256"))
        complete = bool((paired._merge == "both").all() and (paired.status == "ok").all()
                        and hashes_match and (paired.query_requests >= 30).all())
        report = {"backend": backend, "mode": mode, "k": int(k), "attempted_splits": len(rows),
                  "successful_splits": int((rows.status == "ok").sum()),
                  "complete_manifest_coverage": complete, "ordered_row_hashes_match": hashes_match,
                  "scope": "statistical-gates-only; external protocol audit required"}
        report["unattempted_splits"] = int((paired._merge == "left_only").sum())
        report["unexpected_splits"] = int((paired._merge == "right_only").sum())
        report["attempt_status_counts"] = {str(status): int(count) for status, count in rows.status.value_counts().items()}
        successful = rows[rows.status == "ok"]
        for regime, subset in (("all", successful), ("large_pool", successful[successful.eligible_rows >= 8192])):
            metrics = {}
            if len(subset):
                try:
                    for label, denominator in (("global_quality", "global_error"), ("matched_quality", "baseline_error")):
                        metrics[label] = paired_ratio(subset, "candidate_error", denominator)
                    metrics["latency"] = paired_ratio(subset, "candidate_p95_ms", "global_p95_ms")
                except ValueError as error:
                    metrics = {"invalid_measurements": str(error)}
            report[regime] = metrics
        report["numerical_gate_pass"] = False
        if complete and int(k) == 1024 and "global_quality" in report["all"] and "matched_quality" in report["large_pool"]:
            quality = report["large_pool"]["matched_quality"]
            report["numerical_gate_pass"] = bool(report["all"]["global_quality"]["ci95"][1] <= 1.01
                and quality["ratio"] <= .97 and quality["ci95"][1] < 1
                and report["large_pool"]["latency"]["ratio"] <= .70)
        reports.append(report)
    return {"schema_version": 1, "expected_datasets": 142, "expected_splits": 2000,
            "reports": reports, "overall_success_verified": False,
            "notice": "Numerical gates cannot establish model pins, inner validation, eligibility, cache fairness, licensing, or all-backend support."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--measurements", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    from .prepare_split import SPLIT_MANIFEST_SHA256
    manifest_hash = hashlib.sha256(Path(args.manifest).read_bytes()).hexdigest()
    if manifest_hash != SPLIT_MANIFEST_SHA256:
        parser.error("Manifest SHA256 does not match the pinned official split manifest.")
    result = evaluate(pd.read_csv(args.manifest), pd.read_csv(args.measurements))
    result["manifest_sha256"] = manifest_hash
    result["measurements_sha256"] = hashlib.sha256(Path(args.measurements).read_bytes()).hexdigest()
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
