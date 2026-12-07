"""Synthetic replay workload. This is NOT the 97-configuration adoption gate.

Records five repetitions, three fixed configurations, one model change,
scorer-only change, and a 40% preemption. No artificial inference delays.
"""

import argparse
from dataclasses import asdict, replace
import json
import platform
import resource
import statistics
import subprocess
import tempfile
from time import perf_counter

from . import ArtifactCache, ForecastSpec, backtest
from .example import fixture_windows, persistence


def run(repetitions=5):
    measurements = []
    for repetition in range(repetitions):
        with tempfile.TemporaryDirectory() as directory:
            cache = ArtifactCache(directory)
            data = fixture_windows()
            specs = [ForecastSpec("fixture:persistence", "1", "1",
                                  json.dumps(dict(seed=0, configuration=i))) for i in range(3)]
            def measure(scenario, current, score_revision=1):
                started = perf_counter()
                results = [backtest(fixture_windows(), spec=s, forecast=persistence, cache=cache,
                                    scorer=lambda w, p: {"absolute_error_sum": score_revision * sum(
                                        abs(a - b) for a, b in zip(w.targets, p.point))}) for s in current]
                record = dict(repetition=repetition, scenario=scenario,
                              elapsed_seconds=perf_counter() - started,
                              forecast_calls=sum(r.forecast_calls for r in results),
                              cache_hits=sum(r.cache_hits for r in results),
                              rows=sum(len(r.rows) for r in results))
                measurements.append(record)
                return results
            clean = measure("cold", specs)
            warm = measure("warm", specs)
            assert [r.rows for r in clean] == [r.rows for r in warm]
            changed = [replace(specs[0], implementation_revision="2"), *specs[1:]]
            model_change = measure("model_change", changed)
            assert sum(r.forecast_calls for r in model_change) == len(data)
            rescore = measure("scorer_only", changed, score_revision=2)
            assert sum(r.forecast_calls for r in rescore) == 0
            assert [r.rows for r in model_change] == [r.rows for r in rescore]
            assert model_change[0].scores != rescore[0].scores
            with tempfile.TemporaryDirectory() as interrupted:
                def stop(count):
                    if count == int(.4 * len(data)):
                        raise InterruptedError("fixed-40-percent")
                try:
                    backtest(data, spec=specs[0], forecast=persistence,
                             cache=ArtifactCache(interrupted), after_window=stop)
                except InterruptedError:
                    pass
                resumed = backtest(data, spec=specs[0], forecast=persistence,
                                   cache=ArtifactCache(interrupted))
                assert resumed.rows == clean[0].rows
                assert resumed.cache_hits == int(.4 * len(data))
                measurements.append(dict(repetition=repetition, scenario="restart",
                    elapsed_seconds=resumed.elapsed_seconds, forecast_calls=resumed.forecast_calls,
                    cache_hits=resumed.cache_hits, rows=len(resumed.rows)))
    return dict(scope="synthetic contract pilot; official parity and speed gates unmeasured",
                git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                platform=platform.platform(), python=platform.python_version(), seed=0,
                configurations=3, windows_per_configuration=10, repetitions=repetitions,
                peak_rss_raw=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                peak_rss_unit="bytes" if platform.system() == "Darwin" else "KiB",
                measurements=measurements,
                median_seconds={scenario: statistics.median(m["elapsed_seconds"] for m in measurements
                    if m["scenario"] == scenario) for scenario in
                    ("cold", "warm", "model_change", "scorer_only", "restart")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    from pathlib import Path
    Path(args.output).write_text(json.dumps(run(), indent=2) + "\n")


if __name__ == "__main__":
    main()
