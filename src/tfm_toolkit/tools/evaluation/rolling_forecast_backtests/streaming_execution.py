"""One bounded-memory streaming workload arm with common durable outputs.

This is an execution primitive, not a repeated-run adoption benchmark. The
stock_fev arm consumes the supplied native-FEV window factory with the same
forecast callable/scorer; it does not use FEV's metric aggregation.
"""

from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import platform
import resource
import sqlite3
import tempfile
from time import perf_counter

from .fev_workflow import PerWindowCache
from .model_workload import forecast_id, _safe
from .replay import ArtifactCache, ForecastSpec, Window
from .streaming_sink import StreamingOutputSink
from .window_manifest import SQLiteWindowManifest


_ARMS = ("toolkit", "artifact_cache", "stock_fev")


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _int64(value):
    return type(value) is int and -(1 << 63) <= value < (1 << 63)


def run_stream_arm(window_factory, manifest_path, forecasts, *, arm, cache_root,
                   output_dir, scorer, selection_end=None, sync=lambda: None,
                   after_window=None, output_scorer=None):
    """Execute one arm/scenario, retaining at most one caller Window/Forecast.

    Each selected specification opens a fresh iterable from window_factory().
    Specifications are ordered by forecast_id; combination rank is
    spec_rank * manifest.count + zero-based typed window rank. A selection is
    the exact prefix [0, selection_end), independent of source iteration order.
    Partial specifications stop only after every selected key has been seen;
    full specifications exhaust their source to reject trailing duplicates.

    Manifest open/integrity checks and fingerprinting precede timing. Timed work
    includes source generation, dependency validation, cache/predict/score and
    complete common Parquet output flush/fsync. after_window is an excluded
    checkpoint/control callback, invoked after durable forecast-cache commit and
    sink.append (the whole sink remains uncommitted until finish). A callback
    exception or process termination preserves cache files and leaves no output
    COMMITTED marker. Resume into a NEW output directory with the same cache.
    Optional output_scorer(destination, output_manifest, specifications) runs
    after durable output completion inside timing; it can compute official
    global metrics from read-only frozen tensors in upstream source order.
    Cache and output directories must be disjoint. No provider is imported.
    """
    if arm not in _ARMS or not callable(window_factory) or not callable(scorer) or not callable(sync):
        raise ValueError("Supply a supported arm and callable source, scorer and synchronization hook.")
    if output_scorer is not None and not callable(output_scorer):
        raise ValueError("output_scorer must be a callable aggregate evaluator.")
    if after_window is not None and not callable(after_window):
        raise ValueError("after_window must be a checkpoint callback.")
    prepared = []
    for spec, fn in forecasts:
        if not isinstance(spec, ForecastSpec) or not callable(fn):
            raise ValueError("Forecasts must pair ForecastSpec with a callable.")
        prepared.append((forecast_id(spec), spec, fn))
    prepared.sort(key=lambda item: item[0])
    if not prepared or len({identity for identity, _, _ in prepared}) != len(prepared):
        raise ValueError("Supply nonempty distinct forecast specification identities.")
    output = Path(output_dir).absolute()
    cache_path = Path(cache_root).absolute()
    if output.exists():
        raise FileExistsError(output)
    resolved_output, resolved_cache = output.resolve(), cache_path.resolve()
    if arm != "stock_fev" and (resolved_output == resolved_cache or resolved_output in resolved_cache.parents or resolved_cache in resolved_output.parents):
        raise ValueError("Cache and output directories must be disjoint.")

    with SQLiteWindowManifest(manifest_path) as manifest:
        window_count = manifest.count
        manifest_metadata = manifest.metadata
        total = window_count * len(prepared)
        end = total if selection_end is None else selection_end
        if type(end) is not int or not 0 <= end <= total:
            raise ValueError("selection_end must be an integer between zero and total combinations.")
        selection = dict(manifest_sha256=manifest.fingerprint(),
            manifest_canonical_sha256=manifest_metadata["canonical_sha256"],
            forecast_ids=[identity for identity, _, _ in prepared], end=end,
            total_combinations=total, rank_rule="spec_rank * manifest.count + window_rank", rank_base=0)
        selection["sha256"] = sha256(_json(selection).encode()).hexdigest()
        counts = dict(source_generated=0, selected=0, forecast_calls=0, cache_hits=0,
                      completed=0, future_exposure_count=0)
        checkpoint_seconds = 0.
        sync()
        started = perf_counter()
        try:
            output.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix=".stream-seen-", dir=output.parent) as scratch:
                seen = sqlite3.connect(Path(scratch) / "seen.sqlite")
                try:
                    seen.execute("PRAGMA cache_size=-8192")
                    seen.execute("PRAGMA temp_store=FILE")
                    seen.execute("PRAGMA mmap_size=0")
                    seen.execute("PRAGMA journal_mode=DELETE")
                    seen.execute("PRAGMA synchronous=FULL")
                    seen.execute("CREATE TABLE seen (spec_rank INTEGER, window_rank INTEGER, PRIMARY KEY(spec_rank,window_rank)) WITHOUT ROWID")
                    with StreamingOutputSink(output) as sink:
                        cache = ArtifactCache(cache_path) if arm == "toolkit" else (
                            PerWindowCache(cache_path) if arm == "artifact_cache" else None)
                        for spec_rank, (identity, spec, fn) in enumerate(prepared):
                            expected = max(0, min(window_count, end - spec_rank * window_count))
                            if not expected:
                                continue
                            selected_for_spec = 0
                            iterator = iter(window_factory())
                            try:
                                for window in iterator:
                                    counts["source_generated"] += 1
                                    if not isinstance(window, Window):
                                        raise TypeError("Window factory must yield Window objects directly.")
                                    record = manifest.validate(window)
                                    rank = record["rank"]
                                    try:
                                        seen.execute("INSERT INTO seen VALUES (?,?)", (spec_rank, rank))
                                    except sqlite3.IntegrityError as error:
                                        raise ValueError(f"Duplicate source window before inference: {window.inputs.key}") from error
                                    x = window.inputs
                                    if not all(_int64(value) for value in x.timestamps):
                                        raise ValueError("Output timestamps must fit plain signed int64 before inference.")
                                    exposed = sum(o.available_at > x.origin or o.timestamp > x.origin for o in x.history)
                                    exposed += sum(o.available_at > x.origin for o in x.known_future)
                                    counts["future_exposure_count"] += exposed
                                    if exposed:
                                        raise ValueError("Source exposes future observations before inference.")
                                    combo_rank = spec_rank * window_count + rank
                                    if combo_rank >= end:
                                        del window, x
                                        continue
                                    counts["selected"] += 1
                                    selected_for_spec += 1
                                    cache_key = None
                                    if arm == "toolkit":
                                        cache_key = cache.identity(x, spec)
                                        prediction = cache.get(cache_key, len(x.timestamps))
                                    elif arm == "artifact_cache":
                                        cache_key = cache.key(x, spec)
                                        prediction = cache.load(cache_key, len(x.timestamps))
                                    else:
                                        prediction = None
                                    if prediction is None:
                                        counts["forecast_calls"] += 1
                                        prediction = fn(x)
                                        prediction.validate(len(x.timestamps))
                                        if arm == "toolkit":
                                            cache.put(cache_key, prediction)
                                        elif arm == "artifact_cache":
                                            cache.save(cache_key, prediction)
                                    else:
                                        counts["cache_hits"] += 1
                                    prediction.validate(len(x.timestamps))
                                    metrics = scorer(window, prediction)
                                    sink.append(window, spec, prediction, metrics)
                                    counts["completed"] += 1
                                    if after_window is not None:
                                        event = dict(counts, combo_rank=combo_rank, spec_rank=spec_rank,
                                            spec_id=identity, window_key=x.key, cache_key=cache_key,
                                            selection_sha256=selection["sha256"],
                                            elapsed_seconds=perf_counter() - started - checkpoint_seconds)
                                        before_checkpoint = perf_counter()
                                        try:
                                            after_window(event)
                                        finally:
                                            checkpoint_seconds += perf_counter() - before_checkpoint
                                    del window, x, prediction, metrics
                                    if expected < window_count and selected_for_spec == expected:
                                        break
                            finally:
                                close = getattr(iterator, "close", None)
                                if callable(close):
                                    close()
                            if selected_for_spec != expected:
                                raise ValueError(f"Source is missing selected manifest windows: expected {expected}, saw {selected_for_spec}.")
                        if counts["completed"] != end:
                            raise AssertionError("Completed combination count differs from the persisted selection.")
                        logical_output = sink.finish()
                        output_scores = (_safe(output_scorer(output, logical_output,
                            [spec for _, spec, _ in prepared])) if output_scorer is not None else None)
                        _json(output_scores)
                finally:
                    seen.close()
        finally:
            sync()
            elapsed = perf_counter() - started - checkpoint_seconds
        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return dict(scope="streaming arm execution primitive; full97 adoption unverified", arm=arm,
            counts=counts, selection=selection, manifest_metadata=manifest_metadata,
            seen_index=dict(cache_size_KiB=8192, temp_store="FILE", mmap_size=0, journal_mode="DELETE"),
            forecasts=[asdict(spec) for _, spec, _ in prepared],
            elapsed_seconds=elapsed, checkpoint_seconds=checkpoint_seconds,
            output_dir=str(output), cache_root=str(cache_path) if arm != "stock_fev" else None,
            output_manifest=logical_output, output_scores=output_scores,
            process_peak_rss=dict(raw=usage, unit="bytes" if platform.system() == "Darwin" else "KiB",
                scope="whole process high-water mark, includes initialization and earlier work"),
            boundaries="generation, manifest hashing/validation, prediction, common scoring, cache I/O, seen-index I/O, complete common Parquet flush/fsync, optional aggregate output scoring and GPU synchronization; manifest open/fingerprint and callback checkpoints excluded")
