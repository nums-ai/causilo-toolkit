"""Merge disjoint pinned GIFT correctness reports without claiming adoption.

The expected report supplies the original ordered 97-name manifest and common
pins. Include it in ``reports`` too when its completed results should be merged.
This checks reported global metrics, not an unreported per-window NaN population
or independently regenerated windows. Resource receipts remain separate inputs
to the final benchmark review; their peaks cannot be combined by summation.
"""

import argparse
from copy import deepcopy
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import tempfile


SCOPE = "GIFT saved-forecast correctness only; workflow speed unmeasured"
METRICS = {"MASE[0.5]", "mean_weighted_sum_quantile_loss"}
COMMON = ("gift_revision", "data_revision", "manifest_sha256", "staged_manifest_sha256",
          "data_identity_evidence", "dependency_versions", "spec", "seed")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _digest(value, length=64):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{%d}" % length, value) is not None


def _integer(value, minimum=0):
    return type(value) is int and value >= minimum


def _load(path):
    raw = Path(path).read_bytes()
    return json.loads(raw), sha256(raw).hexdigest()


def _names(value, label):
    _require(isinstance(value, list) and value and all(isinstance(v, str) and v for v in value)
             and len(set(value)) == len(value), f"{label} must contain distinct configuration names.")
    return value


def _validate_common(report):
    _require(report.get("scope") == SCOPE, "Expected an original GIFT correctness report.")
    _require(type(report.get("configurations_expected")) is int
             and report["configurations_expected"] == 97, "Expected the 97-configuration protocol.")
    _require(all(key in report for key in COMMON), "Report lacks required pinned evidence.")
    for key in ("gift_revision", "data_revision", "toolkit_commit"):
        _require(_digest(report.get(key), 40), f"Invalid {key}.")
    _require(_digest(report["manifest_sha256"]), "Invalid manifest SHA256.")
    _require(_digest(report["staged_manifest_sha256"]), "Verified staged manifest SHA256 is required.")
    _require(report["data_identity_evidence"] == "upstream_file_digests_verified",
             "Upstream file digest verification is required.")
    observed = report.get("observed_data")
    _require(isinstance(observed, dict) and isinstance(observed.get("files"), list)
             and observed["files"], "Observed data file evidence is missing.")
    _require(_digest(observed.get("manifest_sha256")), "Invalid observed data manifest SHA256.")
    records = observed["files"]
    _require(sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()
             == observed["manifest_sha256"], "Observed data manifest checksum differs.")
    paths = []
    for item in records:
        _require(isinstance(item, dict) and isinstance(item.get("path"), str)
                 and item["path"] and not Path(item["path"]).is_absolute()
                 and ".." not in Path(item["path"]).parts
                 and _integer(item.get("bytes"), 1) and _digest(item.get("sha256")),
                 "Invalid observed data file record.")
        paths.append(item["path"])
    _require(len(set(paths)) == len(paths), "Duplicate observed data file path.")
    _require(isinstance(report["dependency_versions"], dict)
             and set(report["dependency_versions"]) >= {"numpy", "pandas", "gluonts", "datasets"}
             and all(isinstance(v, str) and v for v in report["dependency_versions"].values()),
             "Dependency versions are missing.")
    _require(isinstance(report["spec"], dict)
             and set(report["spec"]) == {"backend", "model_revision", "implementation_revision", "settings_json"}
             and all(isinstance(v, str) and v for v in report["spec"].values()),
             "Forecast specification is missing.")
    _require(_integer(report["seed"]), "Invalid seed.")


def _metric(value):
    if isinstance(value, str):
        _require(value in ("nan", "inf", "-inf"), "Invalid nonfinite metric encoding.")
        return value
    _require(type(value) in (int, float) and math.isfinite(value), "Invalid finite metric value.")
    return value


def _validate_result(result):
    _require(isinstance(result, dict), "Invalid configuration result.")
    windows, rows = result.get("windows"), result.get("output_rows")
    _require(_integer(windows, 1) and _integer(rows, 1) and rows >= 10 * windows and rows % 10 == 0,
             "Invalid window/output row counts for point plus nine deciles.")
    for name in ("fixture_generation_calls", "replay_cache_hits"):
        _require(_integer(result.get(name)) and result[name] <= windows, f"Invalid {name}.")
    _require(type(result.get("unavailable_inputs_exposed")) is int
             and result["unavailable_inputs_exposed"] == 0, "Future inputs were exposed.")
    _require(_digest(result.get("canonical_output_sha256")), "Invalid canonical output SHA256.")
    seconds = result.get("elapsed_seconds")
    _require(type(seconds) in (int, float) and math.isfinite(seconds) and seconds >= 0,
             "Invalid elapsed time.")
    baseline, replay = result.get("baseline"), result.get("replay")
    _require(isinstance(baseline, dict) and isinstance(replay, dict)
             and set(baseline) == set(replay) == METRICS, "Official metric schema differs.")
    for name in METRICS:
        before, after = _metric(baseline[name]), _metric(replay[name])
        if isinstance(before, str) or isinstance(after, str):
            _require(before == after, f"Undefined/nonfinite metric population differs: {name}.")
        else:
            _require(abs(before - after) <= 1e-6, f"Official metric tolerance exceeded: {name}.")


def merge_reports(expected_report, reports, *, allowed_toolkit_commits=None, allow_partial=False):
    """Validate report files and merge disjoint completed configurations.

    Differing toolkit commits require an explicit allowlist. This is provenance
    authorization, not proof that those implementations are equivalent; common
    reference/data/dependency/spec pins must still match exactly.
    """
    expected, expected_sha = _load(expected_report)
    _validate_common(expected)
    names = _names(expected.get("requested_configurations"), "Expected manifest")
    _require(len(names) == 97, "Expected report must request all 97 configurations.")
    allowed = ({expected["toolkit_commit"]} if allowed_toolkit_commits is None
               else set(allowed_toolkit_commits))
    _require(allowed and all(_digest(commit, 40) for commit in allowed)
             and expected["toolkit_commit"] in allowed, "Invalid allowed toolkit commit list.")
    paths = list(reports)
    _require(paths, "Supply at least one report to merge.")
    expected_files = {item["path"]: item for item in expected["observed_data"]["files"]}
    found, provenance, observed_paths = {}, [], set()
    for path in paths:
        report, digest = _load(path)
        _validate_common(report)
        _require(all(report[key] == expected[key] for key in COMMON),
                 f"Common reference/data/dependency/spec pins differ: {path}")
        for item in report["observed_data"]["files"]:
            _require(item == expected_files.get(item["path"]),
                     f"Observed data file differs from expected pinned data: {item['path']}")
            observed_paths.add(item["path"])
        _require(report["toolkit_commit"] in allowed, f"Toolkit commit is not explicitly allowed: {path}")
        requested = _names(report.get("requested_configurations"), "Shard request")
        _require(set(requested) <= set(names), f"Unexpected requested configuration: {path}")
        results = report.get("results")
        _require(isinstance(results, list) and _integer(report.get("configurations_completed"))
                 and report["configurations_completed"] == len(results), "Completed count differs from results.")
        completed = []
        for result in results:
            _validate_result(result)
            name = result.get("configuration")
            _require(isinstance(name, str) and name in requested, "Result is outside its shard request.")
            _require(name not in found, f"Duplicate completed configuration: {name}")
            found[name] = deepcopy(result)
            completed.append(name)
        provenance.append(dict(path=str(path), sha256=digest, toolkit_commit=report["toolkit_commit"],
            requested_configurations=requested, completed_configurations=completed,
            observed_data_manifest_sha256=report["observed_data"]["manifest_sha256"],
            observed_file_count=len(report["observed_data"]["files"])))
    missing = [name for name in names if name not in found]
    _require(allow_partial or not missing, f"Missing {len(missing)} configurations: {missing}")
    missing_files = [name for name in expected_files if name not in observed_paths]
    _require(allow_partial or not missing_files, f"Missing observed data file coverage: {missing_files}")
    results = [found[name] for name in names if name in found]
    observed_files = [item for item in expected["observed_data"]["files"] if item["path"] in observed_paths]
    return dict(scope="Merged GIFT saved-forecast correctness only; backend adoption unverified",
        **{key: deepcopy(expected[key]) for key in COMMON},
        observed_data=dict(files=deepcopy(observed_files),
            manifest_sha256=sha256(json.dumps(observed_files, sort_keys=True).encode()).hexdigest()),
        expected_observed_data_manifest_sha256=expected["observed_data"]["manifest_sha256"],
        expected_report=dict(path=str(expected_report), sha256=expected_sha),
        expected_configurations=names, configurations_expected=97,
        configurations_completed=len(results), complete_fixture_coverage=not missing and not missing_files,
        missing_observed_data_files=missing_files,
        missing_configurations=missing, results=results, source_reports=provenance,
        windows=sum(r["windows"] for r in results), output_rows=sum(r["output_rows"] for r in results),
        fixture_generation_calls=sum(r["fixture_generation_calls"] for r in results),
        replay_cache_hits=sum(r["replay_cache_hits"] for r in results), unavailable_inputs_exposed=0,
        metric_absolute_tolerance=1e-6,
        population_evidence="reported global undefined/nonfinite values only; per-window populations are not supplied",
        resource_evidence="separate bounded-execution receipts required; report elapsed times are not workflow timings",
        allowed_toolkit_commits=sorted(allowed), goal_completion_claimed=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-report", type=Path, required=True)
    parser.add_argument("--reports", type=Path, nargs="+", required=True)
    parser.add_argument("--allowed-toolkit-commit", action="append")
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = merge_reports(args.expected_report, args.reports,
        allowed_toolkit_commits=args.allowed_toolkit_commit, allow_partial=args.allow_partial)
    protected = [args.expected_report, *args.reports]
    _require(args.output.resolve() not in {p.resolve() for p in protected}, "Output must not replace an input report.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=args.output.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(temporary, args.output)
        finally:
            temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
