"""Paired benchmark deltas and uncertainty for the Notion acceptance gate."""

from math import isclose

import numpy as np

SCORES = ("mase", "crps")


def _positive(values):
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Baseline scores and recorded latencies must be finite and positive")
    return values


def _interval(draws):
    return np.quantile(draws, (0.025, 0.975)).tolist()


def paired_quality(candidate, specialist, configurations, *, seed=42, draws=2000):
    """Relative change in official aggregates, with dataset-cluster intervals."""
    dataset_rows = {}
    for i, name in enumerate(configurations):
        dataset_rows.setdefault(name.split("/")[0], []).append(i)
    if not dataset_rows or draws < 1:
        raise ValueError("Expected at least one dataset and bootstrap draw")
    clusters = list(dataset_rows.values())
    rng = np.random.default_rng(seed)
    resamples = [
        np.concatenate([clusters[i] for i in rng.integers(len(clusters), size=len(clusters))])
        for _ in range(draws)
    ]

    results = {}
    for metric in SCORES:
        baseline = _positive([specialist[name][metric] for name in configurations])
        proposed = np.asarray([candidate[name][metric] for name in configurations], dtype=float)
        if not np.isfinite(proposed).all() or (proposed < 0).any():
            raise ValueError(f"Invalid candidate {metric} scores")
        ratios = proposed / baseline

        def relative_change(values):
            if np.any(values == 0):
                return -1.0
            return float(np.expm1(np.log(values).mean()))

        results[metric] = {
            "relative_change": relative_change(ratios),
            "ci95": _interval([relative_change(ratios[rows]) for rows in resamples]),
            "by_configuration": dict(zip(configurations, (ratios - 1).tolist())),
        }
    return results


def paired_latency(reuse, control, *, seed=42, draws=2000):
    """Bootstrap matched replay blocks while preserving consecutive origins.

    Each block contains milliseconds or seconds in the same unit for both arms.
    Pass one block per configuration and repeat, with the same batch sequence.
    """
    if len(reuse) != len(control) or not reuse or draws < 1:
        raise ValueError("Expected the same nonempty timing blocks for both arms")
    pairs = [(_positive(a), _positive(b)) for a, b in zip(reuse, control)]
    if any(a.ndim != 1 or a.shape != b.shape or not a.size for a, b in pairs):
        raise ValueError("Timing blocks must contain the same number of batches")

    lengths = np.array([len(a) for a, _ in pairs])
    blocks = np.repeat(np.arange(len(pairs)), lengths)

    def ranked(arm):
        values = np.concatenate([pair[arm] for pair in pairs])
        order = np.argsort(values)
        return values[order], blocks[order]

    def quantile(counts, values, block_ids, rank):
        # A resampled block contributes the same multiplicity to each of its
        # values. Read the surrounding ranks from the weighted sorted array.
        cumulative = np.cumsum(counts[block_ids])
        rank_lo = int(rank)
        neighbours = np.searchsorted(cumulative, [rank_lo, int(np.ceil(rank))], side="right")
        lo, hi = values[neighbours]
        return float(lo + (hi - lo) * (rank - rank_lo))

    reuse_values, reuse_ids = ranked(0)
    control_values, control_ids = ranked(1)
    reuse_p95, control_p95 = [float(np.quantile(values, .95)) for values in (reuse_values, control_values)]
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(draws):
        sample = rng.integers(len(pairs), size=len(pairs))
        counts = np.bincount(sample, minlength=len(pairs))
        # Sum sampled lengths using the original draws for linear complexity.
        rank = .95 * (int(lengths[sample].sum()) - 1)
        a = quantile(counts, reuse_values, reuse_ids, rank)
        b = quantile(counts, control_values, control_ids, rank)
        deltas.append(1 - a / b)
    return {
        "reuse_p95": reuse_p95, "control_p95": control_p95,
        "samples_per_arm": int(lengths.sum()),
        "reduction": 1 - reuse_p95 / control_p95,
        "ci95": _interval(deltas),
    }


def qualify(candidate, specialist, control, configurations, *, expected_configurations, seed=42):
    """Return a gate decision only after exact coverage for all three arms.

    Each score row is paired with timing blocks and its official split hash.
    """
    configurations = tuple(configurations)
    official = set(expected_configurations)
    if len(configurations) != 97 or set(configurations) != official:
        raise ValueError("The recommendation gate requires the complete official 97-configuration manifest")
    for arm in (candidate, specialist, control):
        if set(arm) != official:
            raise ValueError(f"Incomplete arm coverage: {len(arm)}/{len(official)} configurations")
    configuration_timings = {}
    forecast_parity = {}
    specialist_blocks = []
    for name in configurations:
        rows = [arm[name] for arm in (candidate, control, specialist)]
        hashes = {row["split_sha256"] for row in rows}
        if len(hashes) != 1 or not next(iter(hashes)):
            raise ValueError(f"Official split differs between arms for {name}")
        plans = {row["batch_plan_sha256"] for row in rows}
        if len(plans) != 1 or not next(iter(plans)):
            raise ValueError(f"Replay batch plan differs between arms for {name}")
        blocks = [row["warm_blocks_seconds"] for row in rows]
        shapes = [tuple(map(len, values)) for values in blocks]
        if not shapes[0] or not shapes[0] == shapes[1] == shapes[2] or min(shapes[0]) < 1:
            raise ValueError(f"Replay block lengths differ between arms for {name}")
        quantiles = [float(np.quantile(_positive(np.concatenate(values)), .95)) for values in blocks]
        configuration_timings[name] = {
            **dict(zip(("reuse_p95_seconds", "control_p95_seconds", "specialist_p95_seconds"), quantiles)),
            "warm_samples_per_arm": sum(shapes[0]),
        }
        specialist_blocks.extend(blocks[2])
        reuse_digest, control_digest = [row.get("forecast_sha256") for row in rows[:2]]
        forecast_parity[name] = None if not (reuse_digest and control_digest) else reuse_digest == control_digest

    quality = paired_quality(candidate, specialist, configurations, seed=seed)
    reuse_blocks = [block for name in configurations for block in candidate[name]["warm_blocks_seconds"]]
    control_blocks = [block for name in configurations for block in control[name]["warm_blocks_seconds"]]
    latency = paired_latency(reuse_blocks, control_blocks, seed=seed)
    latency["specialist_p95"] = float(np.quantile(np.concatenate(specialist_blocks), .95))
    latency["by_configuration"] = configuration_timings
    deltas = [quality[metric]["relative_change"] for metric in SCORES]
    speedup = latency["reduction"]
    return {
        "configurations": len(configurations),
        "quality": quality, "latency": latency, "exact_reuse_forecast_parity": forecast_parity,
        "recommend": all(delta <= .02 or isclose(delta, .02, abs_tol=1e-15) for delta in deltas)
        and (speedup >= .30 or isclose(speedup, .30, abs_tol=1e-15)),
    }



def merge_reports(repository, reports):
    """Merge disjoint configuration shards from an arm with the same settings."""
    from .gift_eval import manifest, official_aggregate

    if not reports:
        raise ValueError("Supply at least one scored shard")
    first = reports[0]["run"]
    receipt_fields = ("pool_receipt", "pool_receipts")
    ignored = {"job_id", "initialization_seconds", "group_shard_index", "group_shard_count", *receipt_fields}
    settings = {k: v for k, v in first.items() if k not in ignored}
    rows, execution = {}, []
    for report in reports:
        metadata = report["run"]
        if {k: v for k, v in metadata.items() if k not in ignored} != settings:
            raise ValueError("Shards differ in forecast or execution settings")
        configurations = report["configurations"]
        if set(rows).intersection(configurations):
            raise ValueError("Configuration appears in multiple shards")
        rows.update(configurations)
        record = {
            "job_id": metadata["job_id"], "initialization_seconds": metadata["initialization_seconds"],
            "configurations": list(configurations),
        }
        record.update({key: metadata[key] for key in receipt_fields if key in metadata})
        if "first_process_forecasts" in report:
            record["first_process_forecasts"] = report["first_process_forecasts"]
        execution.append(record)
    expected = set(manifest(repository))
    if not set(rows).issubset(expected):
        raise ValueError("A shard contains a configuration outside the official manifest")
    merged = {"run": settings, "configurations": rows, "coverage": len(rows), "execution": execution}
    if set(rows) == expected:
        merged["official_aggregate"] = official_aggregate(repository, rows)
    return merged

def main():
    import argparse
    import json
    from pathlib import Path

    from .gift_eval import manifest

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gift-repo", required=True, type=Path)
    parser.add_argument("--reuse", type=Path)
    parser.add_argument("--control", type=Path)
    parser.add_argument("--specialist", type=Path)
    parser.add_argument("--merge", type=Path, nargs="+", help="Merge disjoint shards for a single arm")
    args = parser.parse_args()
    if args.merge:
        if args.reuse or args.control or args.specialist:
            parser.error("Use --merge separately from the recommendation gate")
        reports = [json.loads(path.read_text()) for path in args.merge]
        print(json.dumps(merge_reports(args.gift_repo, reports), indent=2, allow_nan=False))
        return
    if not (args.reuse and args.control and args.specialist):
        parser.error("Supply --reuse, --control and --specialist")
    candidate, control, specialist = (
        json.loads(path.read_text()) for path in (args.reuse, args.control, args.specialist)
    )
    runs = [result["run"] for result in (candidate, control, specialist)]
    reused, direct, reference = runs
    if not reused["reuse"] or direct["reuse"] or reference["reuse"] or reference["arm"] != "tabpfn-ts":
        raise ValueError("Supply the reuse arm, its no-reuse control, and the specialist")
    shared = (
        "commit", "seed", "data_revision", "device", "device_type", "batch_size",
        "threads", "cpu_model", "quantiles", "repeats", "warmup",
    )
    for field in shared:
        if not reused[field] == direct[field] == reference[field]:
            raise ValueError(f"Arms differ in {field}")
    for field in ("arm", "model", "python", "pandas", "numpy", "torch", "cuda", "rows_per_horizon"):
        if reused[field] != direct[field]:
            raise ValueError(f"Timing arms differ in {field}")
    names = manifest(args.gift_repo)
    result = qualify(
        candidate["configurations"], specialist["configurations"], control["configurations"],
        names, expected_configurations=names, seed=reused["seed"],
    )
    result["arm"] = reused["arm"]
    arms = (("reuse", candidate), ("control", control), ("specialist", specialist))
    result["official_aggregate"] = {label: report["official_aggregate"] for label, report in arms}
    result["execution"] = {
        label: {
            "run": report["run"],
            "shards": report.get("execution", []),
            "first_process_forecasts": report.get("first_process_forecasts", []),
            "cold_and_warmup_by_configuration": {
                name: {key: row[key] for key in (
                    "first_batch_seconds", "first_batch_seconds_by_shard", "untimed_warmup_seconds",
                ) if key in row}
                for name, row in report["configurations"].items()
            },
        }
        for label, report in arms
    }
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
