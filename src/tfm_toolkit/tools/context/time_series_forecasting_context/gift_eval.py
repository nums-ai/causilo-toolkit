"""Pinned official GIFT-Eval inputs, saved-forecast scoring, and aggregation."""

from contextlib import ExitStack
import csv
import hashlib
from itertools import islice
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from .benchmark import QUANTILES, Window, timing_summary

GIFT_REVISION = "c81dada87a38be2eae3b01042944204c8f949acf"
DATA_REVISION = "30841734ac5cfddbd0c3bad6d09d2b6b32becbb0"
MANIFEST_SHA256 = "f76c589a64440e7c9f4ea2a9083aaa409dc61a38a3e2eef37795d26a2f011f70"
LOADER_SHA256 = "5a3ddfd9701418a43a8a8a15090b6e654645888cdd36912e65fd4a48608da35c"
REFERENCE_SHA256 = "d89f8247cf455a953cdfb961b1ddd8fe452bfd8e3131b641fcc54234b710d949"
METRICS = {
    "mase": "MASE[0.5]",
    "crps": "mean_weighted_sum_quantile_loss",
}
ALIASES = {
    "saugeen": "saugeenday", "temperature_rain": "temperature_rain_with_missing",
    "car_parts": "car_parts_with_missing", "kdd_cup_2018": "kdd_cup_2018_with_missing",
    "loop_seattle": "LOOP_SEATTLE", "sz_taxi": "SZ_TAXI", "m_dense": "M_DENSE",
}
UNSUFFIXED = {
    "hospital", "covid_deaths", "temperature_rain", "car_parts", "restaurant",
    "bizitobs_application", "bizitobs_service",
}


def _csv(path, sha256):
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != sha256:
        raise ValueError(f"GIFT-Eval fixture hash mismatch: {path}")
    return list(csv.DictReader(content.decode().splitlines()))


def manifest(repository):
    rows = _csv(repository / "scripts/dataset_configurations.csv", MANIFEST_SHA256)
    names = tuple(row["dataset"] for row in rows)
    if len(names) != 97 or len(set(names)) != 97:
        raise ValueError("The official GIFT-Eval manifest needs 97 unique configurations")
    return names


def dataset_path(configuration):
    name, frequency, term = configuration.split("/")
    path = ALIASES.get(name, name)
    if name not in UNSUFFIXED and not name.startswith("m4_"):
        path += f"/{frequency}"
    return path, term


def load_dataset(repository, data_root, configuration):
    """Use the official dataset to determine horizons and rolling windows."""
    source = repository / "src/gift_eval/data.py"
    if hashlib.sha256(source.read_bytes()).hexdigest() != LOADER_SHA256:
        raise ValueError("GIFT-Eval loader differs from the pinned source")
    source_root = str(repository / "src")
    if source_root not in sys.path:
        sys.path.insert(0, source_root)
    from gift_eval import data as official

    if Path(official.__file__).resolve() != source.resolve():
        raise ValueError("A different GIFT-Eval Python module is already loaded")
    Dataset = official.Dataset
    env_var = "TFM_GIFT_EVAL_DATA"
    os.environ[env_var] = str(data_root)
    path, term = dataset_path(configuration)
    data = Dataset(path, term, storage_env_var=env_var)
    if data.target_dim > 1:
        return Dataset(path, term, to_univariate=True, storage_env_var=env_var)
    return data


def _entry(entry, horizon):
    target = np.asarray(entry["target"], dtype=float)
    if target.ndim != 1 or not len(target):
        raise ValueError("Expected a nonempty official univariate history")
    start = entry["start"]
    if not isinstance(start, pd.Period):
        raise ValueError("Expected a GluonTS period start")
    # Start-of-period timestamps preserve calendar periods without using labels.
    sample = pd.period_range(start, periods=3).to_timestamp()
    frequency = pd.infer_freq(sample)
    index = pd.date_range(sample[0], periods=len(target), freq=frequency)
    return Window(str(entry["item_id"]), pd.Series(target, index=index), horizon, frequency)


def _signature(dataset, configuration, batch_size, *, include_groups=False):
    split = hashlib.sha256(configuration.encode())
    window_count = 0
    for entry in dataset.test_data.input:
        window_count += 1
        origin = entry["start"] + len(entry["target"]) - 1
        fields = [str(entry["item_id"]), str(entry["start"]), str(origin), dataset.prediction_length]
        split.update(json.dumps(fields, separators=(",", ":")).encode())
        # Include the available target values as well as the window coordinates.
        split.update(np.asarray(entry["target"], dtype="<f8").tobytes())
    split_hash = split.hexdigest()
    plan = hashlib.sha256(f"{split_hash}:{batch_size}:{dataset.windows}:item-major-v1".encode())
    signature = split_hash, plan.hexdigest()
    if include_groups:
        if window_count % dataset.windows:
            raise ValueError("Official input count does not align with the window count")
        items = window_count // dataset.windows
        signature += ((items + batch_size - 1) // batch_size,)
    return signature


def batches(dataset, batch_size):
    """Take a fixed batch of series through each consecutive official origin."""
    windows = dataset.windows
    inputs = iter(dataset.test_data.input)
    while group := list(islice(inputs, windows * batch_size)):
        if len(group) % windows:
            raise ValueError("Unexpected official window count")
        entries = [_entry(entry, dataset.prediction_length) for entry in group]
        for i in range(0, len(entries), windows):
            series = entries[i:i + windows]
            if len({window.series_id for window in series}) != 1:
                raise ValueError("Official test inputs must be grouped by series")
        yield [entries[origin::windows] for origin in range(windows)]


def group_loader(repository, data_root):
    def load(configuration, batch_size):
        data = load_dataset(repository, data_root, configuration)
        return (*_signature(data, configuration, batch_size), batches(data, batch_size))
    return load


def score_saved(dataset, *paths, include_forecast_digest=False):
    """Score saved predictions against official labels, using strict key matching."""
    from gluonts.ev.metrics import MASE, MeanWeightedSumQuantileLoss
    from gluonts.model.evaluation import evaluate_forecasts
    from gluonts.model.forecast import QuantileForecast
    from gluonts.time_feature import get_seasonality

    if not paths:
        raise ValueError("Supply one or more saved forecast files")
    digest = hashlib.sha256()
    horizon = dataset.prediction_length
    with ExitStack() as stack:
        offsets = {}
        for path in paths:
            stream = stack.enter_context(path.open("rb"))
            while True:
                offset = stream.tell()
                line = stream.readline()
                if not line:
                    break
                row = json.loads(line)
                key = row["series_id"], row["origin"]
                if key in offsets:
                    raise ValueError(f"Duplicate forecast key {key}")
                offsets[key] = stream, offset

        def ordered():
            for entry in dataset.test_data.input:
                history_length = len(entry["target"])
                if history_length < 1:
                    raise ValueError("An official window has no observed history")
                start = entry["start"] + history_length
                key = str(entry["item_id"]), (start - 1).start_time.isoformat()
                if key not in offsets:
                    raise ValueError(f"Missing official window forecast {key}")
                stream, offset = offsets.pop(key)
                stream.seek(offset)
                row = json.loads(stream.readline())
                times = pd.period_range(start, periods=horizon).to_timestamp()
                if row["timestamps"] != [value.isoformat() for value in times]:
                    raise ValueError(f"Forecast timestamps differ from the official horizon for {key}")
                values = np.asarray(row["quantiles"], dtype=float)
                if values.shape != (len(QUANTILES), horizon) or not np.isfinite(values).all():
                    raise ValueError(f"Invalid quantiles for {key}")
                if include_forecast_digest:
                    digest.update(json.dumps(key, separators=(",", ":")).encode())
                    digest.update(values.astype("<f8", copy=False).tobytes())
                yield QuantileForecast(values, start, [str(q) for q in QUANTILES], item_id=key[0])

        scores = evaluate_forecasts(
            ordered(), test_data=dataset.test_data,
            metrics=[MASE(), MeanWeightedSumQuantileLoss(QUANTILES)], axis=None, batch_size=512,
            mask_invalid_label=True, allow_nan_forecast=False, seasonality=get_seasonality(dataset.freq),
        )
        if offsets:
            raise ValueError(f"Unexpected saved forecasts for {len(offsets)} windows")
    result = {metric: float(scores[column].iloc[0]) for metric, column in METRICS.items()}
    if include_forecast_digest:
        result["forecast_sha256"] = digest.hexdigest()
    return result


def official_aggregate(repository, results):
    names = manifest(repository)
    if set(results) != set(names):
        raise ValueError("Official aggregate requires all 97 configurations")
    baseline = _csv(repository / "results/Seasonal_Naive/all_results.csv", REFERENCE_SHA256)
    reference = {row["dataset"]: row for row in baseline}
    output = {}
    for metric, column in METRICS.items():
        ratios = np.array([
            results[name][metric] / float(reference[name][f"eval_metrics/{column}"]) for name in names
        ])
        if not np.isfinite(ratios).all() or (ratios < 0).any():
            raise ValueError(f"Invalid {metric} ratio")
        output[metric] = 0.0 if (ratios == 0).any() else float(np.exp(np.log(ratios).mean()))
    return output



def _combine_shard_timing(parts, *, repeats, windows, total_groups):
    """Restore group-major, repeat-major replay order without averaging shard p95s."""
    if len(parts) == 1:
        # Runs before group sharding kept only the warm replay blocks.
        parts = [{"total_groups": total_groups, "group_indices": list(range(total_groups)), **parts[0]}]
    groups = {}
    for shard_index, part in enumerate(parts):
        expected = list(range(shard_index, total_groups, len(parts)))
        blocks = part["warm_blocks_seconds"]
        if part["total_groups"] != total_groups or part["group_indices"] != expected:
            raise ValueError("Timing shards disagree on the official series groups")
        if len(blocks) != len(expected) * repeats or any(len(block) != windows for block in blocks):
            raise ValueError("Timing shard does not cover every repeat and origin")
        for position, group in enumerate(expected):
            groups[group] = blocks[position * repeats:(position + 1) * repeats]
    blocks = [block for group in range(total_groups) for block in groups[group]]
    samples = np.asarray([elapsed for block in blocks for elapsed in block], dtype=float)
    if not samples.size or not np.isfinite(samples).all() or (samples <= 0).any():
        raise ValueError("Warm replay samples must be finite and positive")
    summary = timing_summary(samples)
    if len(parts) == 1:
        return {**parts[0], **summary, "warm_blocks_seconds": blocks}
    return {
        **summary, "warm_blocks_seconds": blocks, "total_groups": total_groups,
        "first_batch_seconds_by_shard": [p["first_batch_seconds"] for p in parts],
        "untimed_warmup_seconds": sum(p["untimed_warmup_seconds"] for p in parts),
    }


def _first_process_forecast(path, coverage):
    """Read the first actual batch in worker order, skipping empty shards."""
    for configuration, record in coverage.items():
        if record["state"] != "predicted":
            # A failed configuration may have run inference before it failed.
            return None
        folder = path / configuration.replace("/", "__")
        timing = json.loads((folder / "timing.json").read_text())
        if timing["first_batch_seconds"] is not None:
            return {"configuration": configuration, "first_batch_seconds": timing["first_batch_seconds"]}
    return None


def main():
    """Run the official CPU scorer over a forecast directory."""
    import argparse

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--gift-repo", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--run", required=True, type=Path, action="append",
                        help="Repeat to score every group shard of the same arm together")
    parser.add_argument("--pool-receipt", nargs=2, action="append", metavar=("JOB_ID", "REQUEST_ID"),
                        help="Record each NUMS Pool receipt used to fetch these saved forecasts")
    args = parser.parse_args()
    repository = args.gift_repo.resolve()
    names = manifest(repository)
    runs = [(path, json.loads((path / "run.json").read_text())) for path in args.run]
    runs.sort(key=lambda row: row[1].get("group_shard_index", 0))
    metadata = runs[0][1].copy()
    if metadata["data_revision"] != DATA_REVISION:
        raise ValueError("The saved forecasts use a different dataset revision")
    count = metadata.get("group_shard_count", 1)
    if [meta.get("group_shard_index", 0) for _, meta in runs] != list(range(count)):
        raise ValueError("Supply every group shard exactly once")
    variable = {"job_id", "initialization_seconds", "group_shard_index"}
    settings = {k: v for k, v in metadata.items() if k not in variable}
    if any({k: v for k, v in meta.items() if k not in variable} != settings for _, meta in runs):
        raise ValueError("Group shards differ in recorded run settings")
    coverage = [json.loads((path / "coverage.json").read_text()) for path, _ in runs]
    if any(not set(report).issubset(names) for report in coverage):
        raise ValueError("Saved coverage contains an unofficial configuration")
    rows = {}
    for name in names:
        if not all(report.get(name, {}).get("state") == "predicted" for report in coverage):
            continue
        locations = [path / name.replace("/", "__") for path, _ in runs]
        data = load_dataset(repository, args.data_root.resolve(), name)
        parts = [json.loads((location / "timing.json").read_text()) for location in locations]
        split, plan, total = _signature(data, name, metadata["batch_size"], include_groups=True)
        if any((split, plan) != (p["split_sha256"], p["batch_plan_sha256"]) for p in parts):
            raise ValueError(f"Scoring inputs or the batch plan differ for {name}")
        timing = _combine_shard_timing(
            parts, repeats=metadata["repeats"], windows=data.windows, total_groups=total,
        )
        rows[name] = {
            **timing, "split_sha256": split, "batch_plan_sha256": plan,
            **score_saved(
                data, *(location / "forecasts.jsonl" for location in locations),
                include_forecast_digest=True,
            ),
        }
    if count > 1:
        metadata["job_id"] = [meta["job_id"] for _, meta in runs]
        metadata["initialization_seconds"] = [meta["initialization_seconds"] for _, meta in runs]
        metadata.pop("group_shard_index", None)
    if args.pool_receipt:
        receipts = [{"job_id": job_id, "request_id": request_id} for job_id, request_id in args.pool_receipt]
        if len(receipts) == 1:
            metadata["pool_receipt"] = receipts[0]
        else:
            metadata["pool_receipts"] = receipts
    outcome = {
        "run": metadata, "coverage": len(rows), "configurations": rows,
        "first_process_forecasts": [
            _first_process_forecast(path, report) for (path, _), report in zip(runs, coverage, strict=True)
        ],
    }
    if len(rows) == len(names):
        outcome["official_aggregate"] = official_aggregate(repository, rows)
    print(json.dumps(outcome, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
