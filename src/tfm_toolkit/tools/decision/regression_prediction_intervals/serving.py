"""Prespecified warm serving timings with point and native-output comparators.

All observations, including failed requests and slow tails, are retained. This
module reports descriptive estimates and uncertainty, never an adoption pass.
"""

import gc
import hashlib
from itertools import permutations
import json
from time import perf_counter_ns, time_ns

import numpy as np
import pandas as pd

from . import RegressionIntervals

SEED = 42
WARMUP = 20
ROUNDS = 30
PAIRS_PER_ROUND = 10
PROTOCOL_NAME = "balanced-warm-serving-v2"
ROUTES = ("point", "cqr", "native_scaled_cqr", "native_scaled_point")


def _positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer.")


def _orders(arms, count, rng):
    choices = list(permutations(arms))
    result = choices * (count // len(choices))
    result += [choices[i] for i in rng.permutation(len(choices))[:count % len(choices)]]
    rng.shuffle(result)
    return [list(order) for order in result]


def measurement_schedule(batch_sizes):
    """Generate the entire fixed-seed schedule before calibration or timing.

    Two-arm blocks have exactly five orders of each kind. Three-arm blocks use
    each permutation once plus four rotating permutations, for exactly fifty
    uses of each of the six permutations across the full 300 triplets.
    """
    rng = np.random.default_rng(SEED)
    cells = {}
    for route in ROUTES:
        for size in batch_sizes:
            key = f"{route}/batch{size}"
            arms = ["base", "interval"] if route == "point" else ["point", "base", "interval"]
            choices = list(permutations(arms))
            choices = [choices[i] for i in rng.permutation(len(choices))]
            blocks = []
            for round_id in range(ROUNDS):
                if len(arms) == 2:
                    orders = choices * 5
                else:
                    orders = choices + [choices[(round_id * 4 + j) % 6] for j in range(4)]
                rng.shuffle(orders)
                blocks.append([list(order) for order in orders])
            cells[key] = {"route": route, "batch_rows": size, "arms": arms,
                          "warmup_orders": _orders(arms, WARMUP, rng), "measurement_orders": blocks}
    keys = list(cells)
    rounds = [[keys[i] for i in rng.permutation(len(keys))] for _ in range(ROUNDS)]
    warmup_cells = [keys[i] for i in rng.permutation(len(keys))]
    return {"seed": SEED, "cells": cells, "warmup_cell_order": warmup_cells,
            "cell_order_by_round": rounds}


def _request(call, query, synchronize):
    observation = {"elapsed_ms": None}
    started = None
    try:
        if call is None:
            raise ValueError("This arm is unavailable because its calibration or capability failed.")
        synchronize()
        observation["wall_start_ns"] = time_ns()
        started = perf_counter_ns()
        observation["monotonic_start_ns"] = started
        call(query)
        synchronize()
        observation["elapsed_ms"] = (perf_counter_ns() - started) / 1e6
    except Exception as error:
        observation["error"] = f"{type(error).__name__}: {error}"
        if started is not None:
            observation["failed_elapsed_ms"] = (perf_counter_ns() - started) / 1e6
    return observation


def _summarize(cell):
    raw = {arm: [] for arm in cell["arms"]}
    round_ids = []
    for request in cell["observations"]:
        if request["phase"] != "measurement":
            continue
        raw[request["arm"]].append(request["elapsed_ms"])
        if request["arm"] == cell["arms"][0]:
            round_ids.append(request["round_id"])
    warmup_failures = {arm: sum(r["phase"] == "warmup" and r["arm"] == arm and r["elapsed_ms"] is None
                                for r in cell["observations"]) for arm in cell["arms"]}
    primary, descriptive, counts = {}, {}, {}
    for arm, values in raw.items():
        valid = [v for v in values if v is not None]
        counts[arm] = {"attempted": len(values), "successful": len(valid), "failed": len(values)-len(valid),
                       "warmup_failed": warmup_failures[arm]}
        descriptive[arm] = float(np.percentile(valid, 95)) if valid else None
        primary[arm] = descriptive[arm] if len(valid) == ROUNDS * PAIRS_PER_ROUND and not warmup_failures[arm] else None
    if cell["route"] == "point":
        # Alias only: no third duplicate point inference was performed.
        raw["point"] = list(raw["base"])
        primary["point"] = primary["base"]
        descriptive["point"] = descriptive["base"]
        counts["point"] = dict(counts["base"])
    def overhead(denominator):
        numerator, denominator = primary["interval"], primary[denominator]
        return float(numerator / denominator - 1) if numerator is not None and denominator is not None and denominator > 0 else None
    cell.update(raw_ms=raw, round_ids=round_ids, sample_counts=counts, p95_ms=primary,
                successful_request_p95_ms=descriptive,
                incremental_base_overhead_fraction=overhead("base"),
                incremental_native_overhead_fraction=overhead("base"),
                total_point_overhead_fraction=overhead("point"),
                overhead_fraction=overhead("base"),
                status="complete" if all(primary[a] is not None for a in cell["arms"]) else "partial_failure")


def serving_measurements(prepared, X_cal, y_cal, X_test, config, scale, *, synchronize=None):
    """Measure point/native/interval requests under the frozen seed42 protocol.

    Pass a no-op ``synchronize`` for CPU fixture tests; the default lazily uses
    CUDA synchronization. Legacy ``warmup``/``repeats`` keys do not alter this
    protocol and are disclosed as ignored. ``latency_batches`` selects cells.
    Native cells make three independently timed requests per triplet, so total
    interval-versus-point cost cannot conceal native uncertainty inference.
    The scaled-point base and interval each make one point plus one native
    request; native CQR reuses its single native request.
    """
    gc_enabled_at_start = gc.isenabled()
    for key, expected in (("serving_seed", SEED), ("serving_warmup", WARMUP),
                          ("serving_rounds", ROUNDS), ("serving_pairs_per_round", PAIRS_PER_ROUND)):
        if key in config and config[key] != expected:
            raise ValueError(f"The frozen protocol requires {key}={expected}.")
    if not len(X_test):
        raise ValueError("Serving measurements require nonempty query rows.")
    if not np.isscalar(scale) or not np.isfinite(scale) or scale <= 0:
        raise ValueError("Proper-train target scale must be finite and positive.")
    requested = config.get("latency_batches", [1, 32, 128])
    if not isinstance(requested, (list, tuple)) or not requested:
        raise ValueError("latency_batches must be a nonempty list of positive integers.")
    sizes = []
    for size in requested:
        _positive_int(size, "batch size")
        sizes.append(min(size, len(X_test)))
    if len(set(sizes)) != len(sizes):
        raise ValueError("Batch sizes must remain unique after limiting to available query rows.")
    schedule = measurement_schedule(sizes)
    if synchronize is None:
        import torch
        synchronize = torch.cuda.synchronize
    if not callable(synchronize) or not callable(getattr(prepared, "predict", None)):
        raise ValueError("Provide a prepared point predictor and callable synchronization.")
    native = getattr(prepared, "quantiles", None)
    native = native if callable(native) else None
    def validated_native(rows):
        if native is None:
            raise ValueError("This arm requires native quantile outputs.")
        bands = native(rows)
        if (not isinstance(bands, pd.DataFrame) or not bands.index.equals(rows.index)
                or list(bands.columns) != ["lower", "upper"]):
            raise ValueError("Native outputs must be aligned lower/upper DataFrame columns.")
        values = bands.to_numpy(dtype=float)
        if not np.isfinite(values).all() or np.any(values[:, 0] > values[:, 1]):
            raise ValueError("Native outputs must be finite and noncrossing before scale clipping.")
        return bands, values
    def native_width(rows):
        bands, values = validated_native(rows)
        with np.errstate(over="ignore", invalid="ignore"):
            widths = values[:, 1]-values[:, 0]
        if not np.isfinite(widths).all():
            raise ValueError("Native interval widths must remain finite before scale clipping.")
        return pd.Series(np.maximum(widths, scale*1e-6), index=bands.index)
    def combined_base(rows):
        point = prepared.predict(rows)
        bands, _ = validated_native(rows)
        return point, bands
    tools, calibrations = {}, {}
    for route in ROUTES:
        started = None
        try:
            if route != "point" and native is None:
                raise ValueError("This route requires native quantile outputs.")
            synchronize()
            started = perf_counter_ns()
            tool = RegressionIntervals(prepared,
                quantiles=native if route in ("cqr", "native_scaled_cqr") else None,
                scale="native_width" if route == "native_scaled_cqr" else native_width if route == "native_scaled_point" else None,
                scale_floor=scale*1e-6)
            tool.calibrate(X_cal, y_cal)
            synchronize()
            tools[route] = tool
            calibrations[route] = {"seconds": (perf_counter_ns()-started)/1e9}
        except Exception as error:
            tools[route] = None
            calibrations[route] = {"rejected": f"{type(error).__name__}: {error}"}
            if started is not None:
                calibrations[route]["failed_seconds"] = (perf_counter_ns()-started)/1e9
    cells, calls = {}, {}
    for key, definition in schedule["cells"].items():
        route = definition["route"]
        tool = tools[route]
        base = prepared.predict if route == "point" else combined_base if route == "native_scaled_point" else native
        semantics = "point prediction" if route == "point" else (
            "one point plus one native quantile request, identical outputs to interval source"
            if route == "native_scaled_point" else "one native quantile request, identical to interval source")
        cells[key] = {"route": route, "batch_rows": definition["batch_rows"],
                      "arms": definition["arms"], "observations": [], "calibration": calibrations[route],
                      "base_semantics": semantics,
                      "point_semantics": "alias of base, no additional request" if route == "point" else "separately timed common point prediction"}
        calls[key] = {"point": prepared.predict, "base": base,
                      "interval": tool.predict if tool is not None else None}
    def collect(key, order, phase, round_id, pair_id):
        cell = cells[key]
        query = X_test.iloc[:cell["batch_rows"]]
        for position, arm in enumerate(order):
            observation = _request(calls[key][arm], query, synchronize)
            observation.update(phase=phase, round_id=round_id, pair_id=pair_id, arm=arm,
                               order=list(order), position=position)
            cell["observations"].append(observation)
    for key in schedule["warmup_cell_order"]:
        for pair_id, order in enumerate(schedule["cells"][key]["warmup_orders"]):
            collect(key, order, "warmup", -1, pair_id)
    for round_id, ordered_cells in enumerate(schedule["cell_order_by_round"]):
        for key in ordered_cells:
            for pair_id, order in enumerate(schedule["cells"][key]["measurement_orders"][round_id]):
                collect(key, order, "measurement", round_id, pair_id)
    for cell in cells.values():
        _summarize(cell)
    return {"protocol": {"name": PROTOCOL_NAME, "seed": SEED,
                "warmup_per_cell": WARMUP, "rounds": ROUNDS, "pairs_per_round": PAIRS_PER_ROUND,
                "samples_per_arm_per_cell": ROUNDS*PAIRS_PER_ROUND,
                "units": "milliseconds", "percentile_method": "numpy linear percentile",
                "timing_scope": "pre-sync excluded; complete request and post-sync included; result disposal unchanged",
                "gc_policy": "unchanged; no forced collections, disabled GC, exclusions or tail clipping",
                "gc_enabled_at_start": gc_enabled_at_start, "gc_enabled_at_end": gc.isenabled(),
                "gc_thresholds": list(gc.get_threshold()), "source_config": dict(config),
                "model_call_unit": "prepared point or native-quantile request; SDK ensemble forwards may be internal",
                "model_call_contract": {"point": "one point prediction per base/interval request",
                    "cqr": "one point prediction for point arm; one native quantile prediction per base/interval request",
                    "native_scaled_cqr": "one point prediction for point arm; one native quantile prediction per base/interval request; native width reuses that request",
                    "native_scaled_point": "one point prediction for point arm; one point plus one native quantile prediction per base/interval request"},
                "prior_measurements_policy": "Keep legacy v1 thirty-pair observations separate; no pooling, replacement or favorable-repeat selection.",
                "requested_batch_sizes": list(requested), "actual_batch_sizes": sizes,
                "declared_cell_count": len(cells), "prespecified_full_cell_count": 12,
                "full_standard_batch_coverage": set(sizes) == {1, 32, 128}, "minimum_uncertainty_family_size": 12,
                "proper_train_target_scale": float(scale), "native_width_floor": float(scale*1e-6),
                "native_width_policy": "finite noncrossing P95-P05 outputs validated before clipping; zero width uses proper-train floor",
                "legacy_timing_keys_ignored": {k: config[k] for k in ("warmup", "repeats") if k in config},
                "schedule_sha256": hashlib.sha256(json.dumps(schedule, sort_keys=True, separators=(",", ":")).encode()).hexdigest()},
            "schedule": schedule, "cells": cells,
            "gate_status": "not assessed; retain failures and original measurements; no automatic success decision"}


def block_bootstrap(measurements, *, iterations=2000, seed=SEED, family_size=12):
    """Paired chronological-block uncertainty for marginal-p95 overhead ratios.

    Resamples complete rounds, retaining all ten paired/triplet observations.
    Familywise upper bounds cover each of the total/incremental estimand
    families separately, not their joint union. This is job-conditional timing
    uncertainty, not dataset-level quality uncertainty or an automatic gate.
    """
    _positive_int(iterations, "iterations")
    if iterations < 2 or iterations > 10000:
        raise ValueError("iterations must be between 2 and 10000.")
    if seed != SEED:
        raise ValueError("The frozen bootstrap seed is 42.")
    if measurements.get("protocol", {}).get("name") != PROTOCOL_NAME:
        raise ValueError("Bootstrap expects v2 observations; retain legacy v1 measurements separately.")
    _positive_int(family_size, "family_size")
    if family_size < max(12, len(measurements["cells"])):
        raise ValueError("family_size must cover the twelve prespecified v2 cells and all declared cells.")
    rng = np.random.default_rng(seed)
    results = {}
    for key, cell in measurements["cells"].items():
        results[key] = {}
        available = []
        for name in ("incremental_native_overhead_fraction", "total_point_overhead_fraction"):
            if cell[name] is None:
                results[key][name] = {"unavailable": "A required arm has failures; no deletion-based confidence interval."}
            else:
                available.append(name)
        if not available:
            continue
        rounds = np.asarray(cell["round_ids"])
        blocks = [np.flatnonzero(rounds == r) for r in sorted(set(rounds.tolist()))]
        if len(blocks) != ROUNDS or any(len(block) != PAIRS_PER_ROUND for block in blocks):
            raise ValueError("Expected all thirty chronological blocks of ten observations.")
        arrays = {arm: np.asarray(values, dtype=float) for arm, values in cell["raw_ms"].items()}
        estimates = {name: [] for name in available}
        for _ in range(iterations):
            indices = np.concatenate([blocks[j] for j in rng.integers(0, len(blocks), len(blocks))])
            interval = np.percentile(arrays["interval"][indices], 95)
            for name, arm in (("incremental_native_overhead_fraction", "base"),
                              ("total_point_overhead_fraction", "point")):
                if name not in estimates:
                    continue
                denominator = np.percentile(arrays[arm][indices], 95)
                estimates[name].append(float(interval/denominator-1) if denominator > 0 else np.nan)
        for name, values in estimates.items():
            if not np.isfinite(values).all():
                results[key][name] = {"unavailable": "Nonpositive resampled denominator."}
                continue
            results[key][name] = {"point_estimate": cell[name],
                "pointwise_95_percent_interval": np.percentile(values, [2.5, 97.5]).tolist(),
                "familywise_one_sided_95_percent_upper": float(np.quantile(values, 1-.05/family_size))}
    return {"seed": seed, "iterations": iterations, "resampling_unit": "chronological round of ten paired/triplet observations",
            "family_size": family_size, "family_scope": "separate total and incremental families; no joint two-family guarantee",
            "confidence_method": "approximate percentile paired-block bootstrap with Bonferroni upper tails; not a finite-sample guarantee",
            "limited_tail_resolution_note": "At 2000 replicates a twelve-cell upper bound uses about eight extreme resamples; report this finite resolution.",
            "cells": results, "gate_status": "not assessed; threshold-crossing uncertainty is not a pass"}
