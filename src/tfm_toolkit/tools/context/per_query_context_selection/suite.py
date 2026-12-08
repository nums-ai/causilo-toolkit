"""Plan and resume the pinned Core2K benchmark matrix without claiming adoption.

Inputs are caller-approved bundles and local checkpoint declarations. Matching
their file hashes and claimed split metadata does not independently establish
source provenance, licensing, per-query eligibility or the adoption criterion.
This module submits no jobs. Run long sweeps in the approved NUMS Pool worker.
Use one serial executor per shard/output root; scheduling is the caller's job.
"""

import argparse
from collections import Counter
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import struct
import time


SPLIT_MANIFEST_SHA256 = "9d384edf87b010b02bd1317e30c2b88db378b9d8d73558256f5c651c5b855d84"
DATA_REVISION = "2ecfe882ccfb814fc27c4de10a64ceefd5d7655c"
EXPECTED_DATASETS, EXPECTED_SPLITS = 142, 2000
BUDGETS = (256, 512, 1024)
VERSIONS = {"causilo": "1.5.1", "kumo": "0.3.0", "tabpfn": "10.3.0"}
PACKAGES = {"causilo": "causilo", "kumo": "structured-data-models", "tabpfn": "tabpfn"}
MODULE = "tfm_toolkit.tools.context.per_query_context_selection.gpu_benchmark"
ARTIFACTS = ("result.json", "predictions.csv", "inner-selection.json", "inner-tuning.json", "amortization-requests.csv")
NOTICE = "File/metadata and artifact integrity checks only; source, licensing, eligibility, complete protocol and numerical gates require separate audit."


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _hex(value, size, name):
    if not isinstance(value, str) or re.fullmatch(f"[0-9a-f]{{{size}}}", value) is None:
        raise ValueError(f"Declare a {size}-character lowercase hexadecimal {name}.")


def _absolute(value, name):
    if not isinstance(value, str) or not Path(value).is_absolute():
        raise ValueError(f"{name} must be an explicit absolute worker path.")
    return value


def load_manifest(path):
    if file_sha256(path) != SPLIT_MANIFEST_SHA256:
        raise ValueError("Official split manifest SHA256 does not match the pinned revision.")
    with Path(path).open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    grouped = {}
    for row in rows:
        required = ("dataset", "split_id", "task_type", "mode", "train_row_sha256", "test_row_sha256")
        if any(not row.get(key) for key in required):
            raise ValueError("Manifest lacks required partition identity fields.")
        if row["task_type"] not in ("regression", "binary", "multiclass") or row["mode"] not in ("light", "default"):
            raise ValueError("Unexpected task type or mode in pinned manifest.")
        for field in ("train_row_sha256", "test_row_sha256"):
            _hex(row[field], 64, field)
        grouped.setdefault((row["dataset"], row["split_id"]), []).append(row)
    partitions = []
    for key, pair in sorted(grouped.items()):
        if len(pair) != 2 or {row["mode"] for row in pair} != {"light", "default"}:
            raise ValueError("Each official partition must appear exactly once per Light/Default mode.")
        if any(len({row[field] for row in pair}) != 1 for field in ("task_type", "train_row_sha256", "test_row_sha256")):
            raise ValueError("Light/Default partition identities or ordered row hashes disagree.")
        partitions.append({field: pair[0][field] for field in
            ("dataset", "split_id", "task_type", "train_row_sha256", "test_row_sha256")})
    if len(partitions) != EXPECTED_SPLITS or len({row["dataset"] for row in partitions}) != EXPECTED_DATASETS:
        raise ValueError("Manifest must cover all 142 datasets and 2000 unique official partitions.")
    if len({row["split_id"] for row in partitions}) != len(partitions):
        raise ValueError("Official split IDs must be globally unique.")
    return partitions


def _backend(config, python):
    allowed = {"backend", "version", "mode", "checkpoints", "python", "size", "regression_summary"}
    if set(config) - allowed:
        raise ValueError("Unknown backend configuration keys; no arbitrary extra argv is accepted.")
    name = config.get("backend")
    if name not in VERSIONS or config.get("version") != VERSIONS[name]:
        raise ValueError("Declare the supported pinned backend version explicitly.")
    modes = {"causilo": ("light", "default"), "kumo": ("local-cached",),
             "tabpfn": ("fit_with_cache", "fit_preprocessors")}
    if config.get("mode") not in modes[name]:
        raise ValueError("Declare an explicit supported backend execution mode.")
    result = dict(config)
    result["python"] = _absolute(config.get("python", python), "Backend Python")
    if name == "kumo":
        if config.get("size") not in ("small", "medium", "large") or config.get("regression_summary") not in ("mean", "median"):
            raise ValueError("Kumo requires explicit size and regression_summary.")
    elif {"size", "regression_summary"} & set(config):
        raise ValueError("size/regression_summary are Kumo-specific settings.")
    checkpoints = config.get("checkpoints")
    if not isinstance(checkpoints, dict) or set(checkpoints) != {"classification", "regression"}:
        raise ValueError("Declare both classification and regression checkpoints for a suite backend.")
    result["checkpoints"] = {}
    for task, checkpoint in checkpoints.items():
        if not isinstance(checkpoint, dict) or set(checkpoint) != {"path", "sha256", "revision"}:
            raise ValueError("Checkpoint declarations require exactly path, sha256 and revision.")
        _absolute(checkpoint["path"], "Checkpoint")
        _hex(checkpoint["sha256"], 64, "checkpoint SHA256")
        if not isinstance(checkpoint["revision"], str) or not checkpoint["revision"].strip():
            raise ValueError("Declare the checkpoint/model revision.")
        result["checkpoints"][task] = dict(checkpoint)
    return result


def _position_hash(positions):
    if (not isinstance(positions, list) or not positions
            or any(isinstance(value, bool) or not isinstance(value, int)
                   or not 0 <= value < 2**63 for value in positions)):
        raise ValueError("Ordered metadata positions must be nonempty nonnegative int64 lists.")
    digest = hashlib.sha256()
    for value in positions:
        digest.update(struct.pack("<q", value))
    return digest.hexdigest()


def _bundle(partition, path):
    if path is None:
        return {"status": "unavailable_bundle", "path": None, "file_sha256": {}, "error": "No approved bundle supplied."}
    root = Path(_absolute(path, "Bundle"))
    hashes = {}
    try:
        hashes = {name: file_sha256(root / name) for name in ("train.csv", "test.csv", "metadata.json")}
        metadata = json.loads((root / "metadata.json").read_text())
        with (root / "test.csv").open(newline="") as stream:
            reader = csv.DictReader(stream, strict=True)
            if not reader.fieldnames:
                raise ValueError("Bundle test.csv has no header.")
            test_rows = sum(1 for _ in reader)
        if not test_rows:
            raise ValueError("Bundle test.csv has no held-out rows.")
        for role in ("train", "test"):
            positions = metadata.get(f"{role}_positions")
            if f"{role}_positions" in metadata:
                if _position_hash(positions) != partition[f"{role}_row_sha256"]:
                    raise ValueError(f"Ordered metadata {role} positions differ from the pinned row hash.")
                if role == "test" and len(positions) != test_rows:
                    raise ValueError("Metadata test positions differ from the actual test.csv row count.")
        for field in ("dataset", "split_id", "task_type", "train_row_sha256", "test_row_sha256"):
            if metadata.get(field) != partition[field]:
                raise ValueError(f"Bundle {field} differs from the pinned partition metadata.")
        if metadata.get("revision") != DATA_REVISION or not metadata.get("license"):
            raise ValueError("Bundle must declare the pinned data revision and reviewed license.")
        if metadata.get("partition") not in ("iid", "grouped", "temporal"):
            raise ValueError("Bundle must declare its split regime.")
        if metadata.get("official_manifest_sha256") != SPLIT_MANIFEST_SHA256:
            raise ValueError("Bundle does not identify the pinned official manifest.")
        inner = metadata.get("inner_validation")
        if (not isinstance(inner, dict) or inner.get("generator") != "DataFoundry.BenchmarkTask.validation_split"
                or inner.get("regime") != metadata["partition"] or not inner.get("folds")):
            raise ValueError("Bundle must declare its source-derived inner-validation plan.")
        if partition["task_type"] != "regression":
            classes = metadata.get("classes")
            if not isinstance(classes, list) or len(classes) < 2 or classes != list(range(len(classes))):
                raise ValueError("Classification bundle must declare encoded task class order.")
        embeddings = metadata.get("embedding_columns", [])
        if (not isinstance(embeddings, list) or not all(isinstance(c, str) and not c.startswith("-") for c in embeddings)
                or len(set(embeddings)) != len(embeddings)):
            raise ValueError("Embedding columns must be an explicit unique list.")
        return {"status": "ready", "path": str(root), "file_sha256": hashes, "embedding_columns": embeddings, "test_rows": test_rows}
    except (OSError, ValueError, TypeError, csv.Error) as error:
        return {"status": "invalid_bundle", "path": str(root), "file_sha256": hashes,
                "error": f"{type(error).__name__}: {error}"}


def _argv(case, output):
    config, partition, bundle = case["backend_config"], case["partition"], case["bundle"]
    name = config["backend"]
    checkpoint = config["checkpoints"]["regression" if partition["task_type"] == "regression" else "classification"]
    argv = [config["python"], "-m", MODULE, "--bundle", bundle["path"], "--backend", name,
            "--task", partition["task_type"], "--device", "cuda", "--code-revision", case["source_commit"],
            "--checkpoint", checkpoint["path"], "--checkpoint-sha256", checkpoint["sha256"],
            "--k", str(case["k"]), "--seed", "42", "--reuse-model", "--include-leaf", "--select-baseline",
            "--tune-selectors", "--include-hybrid", "--candidate-arm", case["candidate_arm"],
            "--bank-global-fraction", str(case["bank_global_fraction"]),
            "--amortized-requests", "1000", "--skip-numeric", "--output", str(output)]
    if case["candidate_arm"] == "bank":
        argv.extend(["--include-bank", "--bank-size", str(case["bank_size"])])
    if name == "causilo":
        argv.extend(["--model-mode", config["mode"]])
    elif name == "kumo":
        argv.extend(["--kumo-size", config["size"], "--regression-summary", config["regression_summary"]])
    else:
        argv.extend(["--tabpfn-fit-mode", config["mode"]])
    if bundle.get("embedding_columns"):
        argv.extend(["--embedding-columns", *bundle["embedding_columns"]])
    return argv


def plan_suite(manifest_path, bundle_map, backend_configs, *, source_commit, output_root, python,
               shard_index=0, shard_count=1, pilot_limit=None, include_default_sensitivity=False,
               candidate_arm="bank", bank_size=8, bank_global_fraction=0.0):
    """Return a deterministic serial plan; missing bundles remain explicit cases.

    Sharding selects full-matrix positions modulo shard_count, then an explicit
    pilot_limit truncates that shard. Backend configurations use backend,
    version, mode, and checkpoints[classification/regression]={path,sha256,revision}.
    Kumo additionally declares size/regression_summary. Paths target the worker.
    """
    _hex(source_commit, 40, "source commit")
    _absolute(output_root, "Output root")
    _absolute(python, "Python")
    if candidate_arm not in ("mixed", "hybrid", "bank"):
        raise ValueError("Prespecify mixed, hybrid, or bank as the candidate arm.")
    if isinstance(bank_size, bool) or not isinstance(bank_size, int) or bank_size < 1:
        raise ValueError("bank_size must be a positive integer.")
    if (isinstance(bank_global_fraction, bool) or not isinstance(bank_global_fraction, (int, float))
            or not math.isfinite(bank_global_fraction) or not 0 <= bank_global_fraction <= 1):
        raise ValueError("bank_global_fraction must be a finite number in [0, 1].")
    bank_global_fraction = float(bank_global_fraction) if bank_global_fraction else 0.0
    if (isinstance(shard_count, bool) or not isinstance(shard_count, int) or shard_count < 1
            or isinstance(shard_index, bool) or not isinstance(shard_index, int) or not 0 <= shard_index < shard_count):
        raise ValueError("Declare a valid zero-based shard index/count.")
    if pilot_limit is not None and (isinstance(pilot_limit, bool) or not isinstance(pilot_limit, int) or pilot_limit < 1):
        raise ValueError("pilot_limit must be an explicit positive integer or None.")
    partitions = load_manifest(manifest_path)
    if not isinstance(bundle_map, dict) or set(bundle_map) - {row["split_id"] for row in partitions}:
        raise ValueError("Bundle map contains unknown split IDs.")
    configs = [_backend(config, python) for config in backend_configs]
    if not configs or len({_digest(config) for config in configs}) != len(configs):
        raise ValueError("Declare at least one unique backend configuration.")
    if include_default_sensitivity:
        defaults = [dict(config, mode="default") for config in configs if config["backend"] == "causilo" and config["mode"] == "light"]
        for config in defaults:
            if _digest(config) not in {_digest(existing) for existing in configs}:
                configs.append(config)
    configs.sort(key=lambda config: (config["backend"], config["mode"] == "default", config["mode"], _digest(config)))
    bundles = {row["split_id"]: _bundle(row, bundle_map.get(row["split_id"])) for row in partitions}
    cases, matrix_position, shard_total = [], 0, 0
    for partition in partitions:
        for config in configs:
            for k in BUDGETS:
                selected = matrix_position % shard_count == shard_index
                matrix_position += 1
                if not selected:
                    continue
                shard_total += 1
                if pilot_limit is not None and len(cases) >= pilot_limit:
                    continue
                identity = {"source_commit": source_commit, "manifest_sha256": SPLIT_MANIFEST_SHA256,
                    "partition": partition, "backend_config": config, "k": k, "bundle": bundles[partition["split_id"]],
                    "candidate_arm": candidate_arm, "bank_size": bank_size if candidate_arm == "bank" else None,
                    "bank_global_fraction": bank_global_fraction}
                case_id = _digest(identity)
                case = {**identity, "case_id": case_id,
                    "purpose": "default-sensitivity" if config["backend"] == "causilo" and config["mode"] == "default" else "primary",
                    "output_dir": str(Path(output_root) / "cases" / case_id)}
                case["argv"] = (_argv(case, Path(case["output_dir"]) / "attempt-0001/artifacts")
                                if case["bundle"]["status"] == "ready" else None)
                cases.append(case)
    names = sorted({config["backend"] for config in configs})
    plan = {"schema_version": 1, "source_commit": source_commit, "manifest_sha256": SPLIT_MANIFEST_SHA256,
            "output_root": output_root, "full_success_verified": False, "notice": NOTICE,
            "planned_coverage": {"expected_datasets": EXPECTED_DATASETS, "expected_splits": EXPECTED_SPLITS,
                "budgets": list(BUDGETS), "backend_configurations": configs,
                "candidate_arm": candidate_arm, "bank_size": bank_size if candidate_arm == "bank" else None,
                "bank_global_fraction": bank_global_fraction,
                "missing_required_backends": sorted(set(VERSIONS) - set(names)),
                "missing_primary_backends": sorted(set(VERSIONS) - {config["backend"] for config in configs
                    if config["backend"] != "causilo" or config["mode"] == "light"}),
                "full_matrix_cases": len(partitions) * len(configs) * len(BUDGETS),
                "shard_index": shard_index, "shard_count": shard_count, "shard_cases": shard_total,
                "pilot_limit": pilot_limit, "selected_cases": len(cases),
                "selected_datasets": len({case["partition"]["dataset"] for case in cases}),
                "selected_splits": len({case["partition"]["split_id"] for case in cases}),
                "bundle_status_counts": dict(Counter(bundle["status"] for bundle in bundles.values()))},
            "cases": cases}
    plan["plan_sha256"] = _digest(plan)
    return plan


def _identity(case):
    return {field: case[field] for field in ("source_commit", "manifest_sha256", "partition", "backend_config", "k", "bundle", "candidate_arm", "bank_size", "bank_global_fraction")}


def _positive(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value > 0


def _verify_result(case, artifacts):
    result = json.loads((artifacts / "result.json").read_text())
    config, partition = case["backend_config"], case["partition"]
    checkpoint = config["checkpoints"]["regression" if partition["task_type"] == "regression" else "classification"]
    if result.get("git_commit") != case["source_commit"] or result.get("checkpoint_sha256") != checkpoint["sha256"]:
        raise ValueError("Result source/checkpoint identity differs from the plan.")
    if result.get("git_dirty") is True:
        raise ValueError("Result came from a modified checkout rather than the frozen source.")
    sidecar = Path(checkpoint["path"]).with_name("config.json")
    if result.get("checkpoint_config_sha256") != (file_sha256(sidecar) if sidecar.exists() else None):
        raise ValueError("Current checkpoint configuration differs from the measured sidecar.")
    expected = {"backend": config["backend"], "device": "cuda", "code_revision": case["source_commit"],
        "task": partition["task_type"], "k": case["k"], "seed": 42, "reuse_model": True,
        "include_leaf": True, "select_baseline": True, "tune_selectors": True, "include_hybrid": True,
        "amortized_requests": 1000, "preflight_query_limit": None, "skip_numeric": True, "bundle": case["bundle"]["path"],
        "checkpoint": checkpoint["path"], "checkpoint_sha256": checkpoint["sha256"], "output": str(artifacts),
        "embedding_columns": case["bundle"].get("embedding_columns", []), "candidate_arm": case["candidate_arm"],
        "include_bank": case["candidate_arm"] == "bank", "bank_global_fraction": case["bank_global_fraction"]}
    if case["candidate_arm"] == "bank":
        expected["bank_size"] = case["bank_size"]
    if result.get("candidate_arm") != case["candidate_arm"]:
        raise ValueError("Result candidate arm differs from its prespecified choice.")
    if config["backend"] == "causilo":
        expected["model_mode"] = config["mode"]
    elif config["backend"] == "kumo":
        expected.update(kumo_size=config["size"], regression_summary=config["regression_summary"])
    else:
        expected["tabpfn_fit_mode"] = config["mode"]
    if any(result.get("config", {}).get(key) != value for key, value in expected.items()):
        raise ValueError("Result configuration differs from the planned command.")
    if result.get("versions", {}).get(PACKAGES[config["backend"]]) != config["version"]:
        raise ValueError("Measured backend version differs from its pin.")
    if result.get("backend_execution", {}).get("mode") != config["mode"]:
        raise ValueError("Measured backend execution mode differs from its declaration.")
    split = result.get("split", {})
    if any(split.get(key) != partition[key] for key in partition):
        raise ValueError("Result split metadata differs from the pinned partition.")
    if split.get("file_sha256") != case["bundle"]["file_sha256"]:
        raise ValueError("Result bundle file hashes differ from the plan.")
    metadata = json.loads((Path(case["bundle"]["path"]) / "metadata.json").read_text())
    if partition["task_type"] != "regression" and split.get("classes") != metadata.get("classes"):
        raise ValueError("Result class order differs from the hashed bundle metadata.")
    if result.get("baseline_selection", {}).get("selected") not in (("fixed", "mixed", "leaf", "native_fixed") if config["backend"] == "causilo" else ("fixed", "mixed", "leaf")):
        raise ValueError("Result lacks inner-selected strongest baseline evidence.")
    tuned = ("mixed", "leaf", "hybrid", "bank") if case["candidate_arm"] == "bank" else ("mixed", "leaf", "hybrid")
    if not all(result.get("inner_tuning", {}).get(name) for name in tuned):
        raise ValueError("Result lacks declared selector tuning artifacts.")
    for arm in _arms(case["candidate_arm"], config["backend"]):
        record = result.get("results", {}).get(arm, {})
        error = record.get("error")
        if (not isinstance(error, (int, float)) or isinstance(error, bool) or not math.isfinite(error) or error < 0
                or not _positive(record.get("p95_single_query_ms")) or not isinstance(record.get("requests"), int)
                or record["requests"] < 1 or record["requests"] != case["bundle"]["test_rows"]
                or record.get("timing_requests", record["requests"]) < 30):
            raise ValueError(f"Incomplete/invalid outer measurements for {arm}.")
        if arm != "matched_neighbor_knn":
            amortization = record.get("actual_amortization", {})
            if amortization.get("requests") != 1000 or not _positive(amortization.get("wall_ms")):
                raise ValueError(f"Missing actual 1000-request timing for {arm}.")
        if arm not in ("global", "matched_neighbor_knn") and not result.get("retrieval_checks", {}).get(arm, {}).get("peer_and_order_independent"):
            raise ValueError(f"Missing retrieval independence evidence for {arm}.")
    if json.loads((artifacts / "inner-selection.json").read_text()) != result["baseline_selection"]:
        raise ValueError("Inner selection artifact differs from the result receipt.")
    if json.loads((artifacts / "inner-tuning.json").read_text()) != result["inner_tuning"]:
        raise ValueError("Inner tuning artifact differs from the result receipt.")
    _verify_requests(result, artifacts, case["bundle"]["test_rows"])
    from .rescore_pilot import rescore
    rescored = rescore(artifacts / "predictions.csv")["scores"]
    for arm in _arms(case["candidate_arm"], config["backend"]):
        timing_count = rescored[arm]["timing_requests"]
        if timing_count < 30 or timing_count != result["results"][arm].get("timing_requests", result["results"][arm]["requests"]):
            raise ValueError("Latency sample counts differ from replay or have fewer than 30 requests.")
        for field in ("error", "p95_single_query_ms"):
            if not math.isclose(rescored[arm][field], result["results"][arm][field], rel_tol=1e-6, abs_tol=1e-12):
                raise ValueError(f"CPU-rescored {arm} {field} differs from its measurement receipt.")
    if any((artifacts / name).stat().st_size == 0 for name in ARTIFACTS):
        raise ValueError("A required artifact is empty.")
    names = list(ARTIFACTS)
    if (artifacts / "latency-requests.csv").exists():
        names.append("latency-requests.csv")
    return {name: file_sha256(artifacts / name) for name in names}


def _arms(candidate, backend=None):
    return ("global", "fixed", "mixed", "leaf", "hybrid") + (("bank",) if candidate == "bank" else ()) + (("native_fixed",) if backend == "causilo" else ()) + ("matched_neighbor_knn",)


def _verify_requests(result, artifacts, expected_test_rows):
    arms = _arms(result["candidate_arm"], result["config"]["backend"])
    counts, identities = Counter(), {arm: hashlib.sha256() for arm in arms}
    task = result["split"]["task_type"]
    classes = result["split"].get("classes")
    with (artifacts / "predictions.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            arm = row["arm"]
            if row.get("task_type") != task:
                raise ValueError("Saved request task type differs from the pinned split.")
            if arm not in arms or int(row["query_position"]) != counts[arm]:
                raise ValueError("Prediction requests must be complete, ordered and unique per arm.")
            if not _positive(float(row["latency_ms"])) or not math.isfinite(float(row["target"])):
                raise ValueError("Prediction requests contain invalid timing or targets.")
            if task == "regression":
                if not math.isfinite(float(row["prediction"])):
                    raise ValueError("Saved regression prediction is nonfinite.")
            else:
                values = json.loads(row["prediction"])
                if (json.loads(row["classes"]) != classes or not isinstance(values, list) or len(values) != len(classes)
                        or not all(isinstance(value, (int, float)) and math.isfinite(value) and 0 <= value <= 1 for value in values)
                        or abs(sum(values) - 1) > 1e-6):
                    raise ValueError("Saved probability rows do not match the declared classes.")
            identities[arm].update(json.dumps([counts[arm], row["target"]], separators=(",", ":")).encode())
            counts[arm] += 1
    if any(counts[arm] != expected_test_rows or counts[arm] != result["results"][arm]["requests"] for arm in arms):
        raise ValueError("Saved prediction counts differ from actual test.csv rows or result measurements.")
    if len({digest.hexdigest() for digest in identities.values()}) != 1:
        raise ValueError("Prediction arms do not share held-out query identities and targets.")
    amortized = Counter()
    with (artifacts / "amortization-requests.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            arm = row["arm"]
            if (arm not in arms[:-1] or int(row["request_position"]) != amortized[arm]
                    or not 0 <= int(row["query_position"]) < counts[arm] or not _positive(float(row["latency_ms"]))):
                raise ValueError("Saved amortization requests are incomplete or invalid.")
            amortized[arm] += 1
    if any(amortized[arm] != 1000 for arm in arms[:-1]):
        raise ValueError("Expected 1000 saved amortization requests for every TFM arm.")


def _validated_receipt(case, receipt, case_dir):
    if (receipt.get("status") != "complete" or receipt.get("case_id") != case["case_id"]
            or receipt.get("source_commit") != case["source_commit"]
            or receipt.get("bundle_file_sha256") != case["bundle"]["file_sha256"]
            or receipt.get("backend_config_sha256") != _digest(case["backend_config"])):
        raise ValueError("Completion receipt source/configuration/bundle identity differs.")
    attempt_name = receipt["attempt"]
    if not re.fullmatch(r"attempt-[0-9]{4,}", attempt_name):
        raise ValueError("Invalid receipt attempt path.")
    actual = _verify_result(case, case_dir / attempt_name / "artifacts")
    if actual != receipt.get("artifact_sha256"):
        raise ValueError("Completed artifact hashes changed.")
    return attempt_name


def _write(path, value):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _executor(argv, *, timeout, log_path):
    """Bound one owned subprocess group; never signal unrelated workloads."""
    with log_path.open("xb") as log:
        process = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            return subprocess.CompletedProcess(argv, process.wait(timeout=timeout))
        except BaseException:
            try:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=10)
            except ProcessLookupError:
                pass
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
            raise


def execute_suite(plan, *, timeout_seconds, executor=None, retry_failed=False):
    """Execute serial cases, retaining every attempt; skip only verified completions.

    A prior unconfirmed/running attempt is never automatically restarted.
    Failed/time-out attempts need explicit retry_failed=True. The caller must
    reconcile unconfirmed attempts with its actual scheduler/process state.
    """
    if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, int) or timeout_seconds < 1:
        raise ValueError("Declare a positive integer per-case timeout_seconds.")
    if plan.get("manifest_sha256") != SPLIT_MANIFEST_SHA256 or plan.get("full_success_verified") is not False:
        raise ValueError("Execute only an explicitly unverified plan for the pinned manifest.")
    if plan.get("plan_sha256") != _digest({key: value for key, value in plan.items() if key != "plan_sha256"}):
        raise ValueError("Suite plan changed after its deterministic planning snapshot.")
    executor = _executor if executor is None else executor
    outcomes, checked_checkpoints = [], {}
    for case in plan["cases"]:
        if (case.get("source_commit") != plan.get("source_commit") or case.get("manifest_sha256") != SPLIT_MANIFEST_SHA256
                or case.get("k") not in BUDGETS):
            raise ValueError("Case source, manifest, or budget differs from the suite plan.")
        if _backend(case["backend_config"], case["backend_config"]["python"]) != case["backend_config"]:
            raise ValueError("Case backend configuration is not normalized.")
        if _digest(_identity(case)) != case["case_id"]:
            raise ValueError("Case identity was edited after planning.")
        expected_dir = Path(plan["output_root"]) / "cases" / case["case_id"]
        if Path(case["output_dir"]) != expected_dir:
            raise ValueError("Case output path differs from the plan root.")
        outcome = {"case_id": case["case_id"], "dataset": case["partition"]["dataset"],
            "split_id": case["partition"]["split_id"], "backend": case["backend_config"]["backend"],
            "mode": case["backend_config"]["mode"], "k": case["k"]}
        outcomes.append(outcome)
        if case["bundle"]["status"] != "ready":
            outcome.update(status=case["bundle"]["status"], error=case["bundle"].get("error"))
            continue
        if case["argv"] != _argv(case, expected_dir / "attempt-0001/artifacts"):
            raise ValueError("Planned argv differs from the fixed benchmark workflow.")
        try:
            if any(file_sha256(Path(case["bundle"]["path"]) / name) != expected
                   for name, expected in case["bundle"]["file_sha256"].items()):
                raise ValueError("Bundle files changed after planning.")
            config = case["backend_config"]
            checkpoint = config["checkpoints"]["regression" if case["partition"]["task_type"] == "regression" else "classification"]
            key = (checkpoint["path"], checkpoint["sha256"])
            stat = Path(checkpoint["path"]).stat()
            signature = (stat.st_size, stat.st_mtime_ns)
            if checked_checkpoints.get(key) != signature:
                if file_sha256(checkpoint["path"]) != checkpoint["sha256"]:
                    raise ValueError("Checkpoint file does not match the declared SHA256.")
                checked_checkpoints[key] = signature
        except (OSError, ValueError) as error:
            outcome.update(status="input_changed_or_unavailable", error=f"{type(error).__name__}: {error}")
            continue
        expected_dir.mkdir(parents=True, exist_ok=True)
        completed = expected_dir / "complete.json"
        if completed.exists():
            try:
                receipt = json.loads(completed.read_text())
                attempt_name = _validated_receipt(case, receipt, expected_dir)
                outcome.update(status="resumed_complete", attempt=attempt_name)
                continue
            except Exception as error:
                outcome.update(status="invalid_complete_receipt", error=f"{type(error).__name__}: {error}")
                continue
        attempts = sorted(path for path in expected_dir.glob("attempt-*") if path.is_dir())
        if attempts:
            try:
                previous = json.loads((attempts[-1] / "receipt.json").read_text())
            except (OSError, ValueError):
                previous = {}
            if not isinstance(previous, dict):
                previous = {}
            if previous.get("status") == "complete":
                try:
                    attempt_name = _validated_receipt(case, previous, expected_dir)
                    _write(completed, previous)
                    outcome.update(status="resumed_complete", attempt=attempt_name)
                except Exception as error:
                    outcome.update(status="invalid_complete_receipt", error=f"{type(error).__name__}: {error}")
                continue
            if previous.get("status") not in ("failed", "timeout", "invalid_artifacts"):
                outcome.update(status="unconfirmed_previous_attempt", attempt=attempts[-1].name)
                continue
            if not retry_failed:
                outcome.update(status="retained_previous_failure", attempt=attempts[-1].name,
                               previous_status=previous["status"])
                continue
        number = max([int(path.name.split("-")[-1]) for path in attempts] + [0]) + 1
        attempt = expected_dir / f"attempt-{number:04d}"
        attempt.mkdir()
        artifacts = attempt / "artifacts"
        argv = _argv(case, artifacts)
        receipt = {"schema_version": 1, "case_id": case["case_id"], "attempt": attempt.name,
            "status": "running", "argv": argv, "timeout_seconds": timeout_seconds,
            "source_commit": case["source_commit"], "bundle_file_sha256": case["bundle"]["file_sha256"],
            "backend_config_sha256": _digest(case["backend_config"])}
        _write(attempt / "receipt.json", receipt)
        start = time.monotonic()
        try:
            process = executor(argv, timeout=timeout_seconds, log_path=attempt / "process.log")
            receipt["returncode"] = process.returncode
            if process.returncode != 0:
                receipt["status"] = "failed"
            else:
                receipt["artifact_sha256"] = _verify_result(case, artifacts)
                receipt["status"] = "complete"
        except subprocess.TimeoutExpired as error:
            receipt.update(status="timeout", error=str(error))
        except Exception as error:
            receipt.update(status="invalid_artifacts", error=f"{type(error).__name__}: {error}")
        receipt["elapsed_seconds"] = time.monotonic() - start
        _write(attempt / "receipt.json", receipt)
        if receipt["status"] == "complete":
            _write(completed, receipt)
        outcome.update(status=receipt["status"], attempt=attempt.name)
    return {"schema_version": 1, "full_success_verified": False, "notice": NOTICE,
            "planned_coverage": plan["planned_coverage"], "status_counts": dict(Counter(row["status"] for row in outcomes)),
            "outcomes": outcomes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    planning = commands.add_parser("plan")
    for name in ("manifest", "bundles", "backends", "source-commit", "output-root", "python", "plan-file"):
        planning.add_argument(f"--{name}", required=True)
    planning.add_argument("--shard-index", type=int, default=0)
    planning.add_argument("--shard-count", type=int, default=1)
    planning.add_argument("--pilot-limit", type=int)
    planning.add_argument("--include-default-sensitivity", action="store_true")
    planning.add_argument("--candidate-arm", choices=("mixed", "hybrid", "bank"), default="bank")
    planning.add_argument("--bank-size", type=int, default=8)
    planning.add_argument("--bank-global-fraction", type=float, default=0.0)
    execution = commands.add_parser("execute")
    execution.add_argument("--plan-file", required=True)
    execution.add_argument("--timeout-seconds", type=int, required=True)
    execution.add_argument("--report-file", required=True)
    execution.add_argument("--retry-failed", action="store_true")
    args = parser.parse_args()
    if args.command == "plan":
        plan = plan_suite(args.manifest, json.loads(Path(args.bundles).read_text()),
            json.loads(Path(args.backends).read_text()), source_commit=args.source_commit,
            output_root=args.output_root, python=args.python, shard_index=args.shard_index,
            shard_count=args.shard_count, pilot_limit=args.pilot_limit,
            include_default_sensitivity=args.include_default_sensitivity,
            candidate_arm=args.candidate_arm, bank_size=args.bank_size, bank_global_fraction=args.bank_global_fraction)
        _write(Path(args.plan_file), plan)
    else:
        report = execute_suite(json.loads(Path(args.plan_file).read_text()), timeout_seconds=args.timeout_seconds,
                               retry_failed=args.retry_failed)
        _write(Path(args.report_file), report)


if __name__ == "__main__":
    main()
