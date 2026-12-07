"""Audit full coverage and compare saved predictions without model inference."""
import argparse
from collections import defaultdict
from contextlib import contextmanager
import json
import hashlib
import math
import zipfile
from pathlib import Path

import numpy as np

from .benchmark import MANIFEST, digest, metrics

ROUTES = ("pyod-knn", "pyod-iforest", "causilo-residual", "kumo-residual",
          "tabpfn-residual", "tabpfn-density")


def paired_interval(differences, seed=2026, draws=10000):
    values = np.asarray(differences, dtype=float)
    if len(values) < 2:
        return None
    rng = np.random.default_rng(seed)
    means = values[rng.integers(len(values), size=(draws, len(values)))].mean(axis=1)
    return [float(x) for x in np.quantile(means, [.025, .975])]



def paired_latency_interval(warm, control, seed=2026, draws=10000):
    warm, control = np.asarray(warm), np.asarray(control)
    if len(warm) < 2:
        return None
    rng = np.random.default_rng(seed)
    positions = rng.integers(len(warm), size=(draws,len(warm)))
    reduction = 1-warm[positions].mean(axis=1)/control[positions].mean(axis=1)
    return [float(v) for v in np.quantile(reduction,[.025,.975])]




@contextmanager
def prediction_arrays(record):
    # Own the file handle even when corrupt ZIP construction raises before
    # numpy's archive context manager has been entered.
    with open(record["predictions"],"rb") as stream:
        loaded = np.load(stream,allow_pickle=False)
        if not hasattr(loaded,"files"):
            raise ValueError("Predictions must be an NPZ archive")
        with loaded as arrays:
            yield arrays


def verify_artifact(record):
    """Recompute quality and p95 rather than accepting stale JSON summaries."""
    if digest(record["predictions"]) != record["predictions_sha256"]:
        raise ValueError("Saved prediction hash mismatch")
    with prediction_arrays(record) as saved:
        measured = metrics(saved["y"],saved["scores"])
        if len(saved["y"]) != len(record["split"]["test_ids"]):
            raise ValueError("Prediction count differs from frozen test split")
    for key,value in measured.items():
        if not np.isclose(record["metrics"][key],value,rtol=0,atol=1e-12):
            raise ValueError("Stored quality differs from saved predictions: " + key)
    split = dict(record["split"])
    claimed = split.pop("split_sha256")
    if hashlib.sha256(json.dumps(split,sort_keys=True).encode()).hexdigest() != claimed:
        raise ValueError("Split metadata hash mismatch")
    measurement = record["metrics"]
    repeats = measurement["repeats"]
    if measurement["batch_size"] != 256 or not isinstance(repeats,int) or repeats < 1:
        raise ValueError("Invalid fixed 256-row batch/repeat protocol")
    count = len(record["split"]["test_ids"])
    if measurement["scored_rows"] != count:
        raise ValueError("Scored-row count differs from frozen test split")
    batches = math.ceil(count/256)
    timings = np.asarray(measurement["batch_seconds"],dtype=float)
    if timings.ndim != 1 or len(timings) != batches*repeats:
        raise ValueError("Batch latency observation count differs from complete repeated scoring")
    totals = np.asarray(measurement["total_batch_seconds"],dtype=float)
    if totals.shape != (repeats,) or not np.allclose(
            totals,timings.reshape(repeats,batches).sum(axis=1),rtol=1e-12,atol=1e-9):
        raise ValueError("Total batch runtime differs from measured batches")
    if not len(timings) or not np.isfinite(timings).all() or (timings <= 0).any():
        raise ValueError("Invalid batch latency observations")
    if not np.isclose(np.percentile(timings,95),record["metrics"]["warm_p95_seconds"],rtol=0,atol=1e-12):
        raise ValueError("Stored p95 differs from measured batches")


def verify_quality_pair(left,right,*,same_train):
    for key in ("dataset_path","dataset_sha256","source","seed"):
        if left[key] != right[key]:
            raise ValueError("Quality reference data mismatch: " + key)
    # CPU references may use more training rows; both foundation methods must
    # use the identical deterministic train cap and exact train row order.
    fields = ("test_ids","query_scale","query_offset","original_rows","sampled_rows")
    if same_train:
        fields += ("train_ids","train_cap")
    for key in fields:
        if left["split"][key] != right["split"][key]:
            raise ValueError("Quality reference split/budget mismatch: " + key)
    for key in ("batch_size","scored_rows"):
        if left["metrics"][key] != right["metrics"][key]:
            raise ValueError("Quality reference batch mismatch: " + key)
    with prediction_arrays(left) as a, prediction_arrays(right) as b:
        np.testing.assert_array_equal(a["y"],b["y"])


def pairing_problems(left,right,keys,*,same_train):
    problems = []
    for key in sorted(keys):
        try:
            verify_quality_pair(left[key],right[key],same_train=same_train)
        except (OSError,ValueError,KeyError,AssertionError,zipfile.BadZipFile) as error:
            problems.append(dict(key=key,error=str(error)))
    return problems


def summarize(records):
    manifest = json.loads(MANIFEST.read_text())
    expected = defaultdict(set)
    suites = {}
    for entry in manifest["files"]:
        suites[entry["source"]] = entry["suite"]
        for seed in entry["seeds"]:
            expected[entry["source"]].add((entry["path"], seed))
    grouped = defaultdict(dict)
    configurations = {}
    excluded = []
    for original in records:
        record = dict(original)
        if "provenance" not in record:
            excluded.append({"error": record.get("error"), "reason": "missing provenance"})
            continue
        config = record["provenance"]["config"]
        if record.get("suite") == "synthetic":
            continue
        if record["provenance"]["manifest_sha256"] != digest(MANIFEST):
            raise ValueError("Manifest hash mismatch")
        route = config["route"]
        arm = route + ("/control" if config["disable_reuse"] else "")
        if route == "tabpfn-density":
            arm += f'/p{config["permutations"]}'
        key = (record.get("dataset_path", config.get("manifest_path")), config["seed"])
        variable_fields = {"seed", "output", "data", "manifest_path"}
        signature = {k:v for k,v in config.items() if k not in variable_fields}
        if arm in configurations and configurations[arm] != signature:
            raise ValueError(f"Mixed scorer configurations for {arm}; report separately")
        configurations[arm] = signature
        if key in grouped[arm]:
            raise ValueError(f"Duplicate outcome for {arm} {key}; select one frozen configuration")
        if key not in expected.get(record.get("source"), set()):
            excluded.append(dict(arm=arm, key=key, error=record.get("error")))
        else:
            if record["status"] == "ok":
                try:
                    verify_artifact(record)
                except (OSError,ValueError,KeyError,AssertionError,zipfile.BadZipFile) as error:
                    record.update(status="invalid",error=str(error))
            grouped[arm][key] = record
    arms = list(ROUTES[:-1]) + ["tabpfn-density/p1", "tabpfn-density/p3", "tabpfn-density/p10"]
    arms += [r+"/control" for r in ROUTES if r.endswith("residual")]
    result = dict(manifest_sha256=digest(MANIFEST), configurations=configurations, excluded=excluded, arms={}, comparisons={},
                  conclusion="inconclusive", success_criterion_met=False)
    for arm in arms:
        outcomes, per_source = grouped[arm], {}
        for source, keys in expected.items():
            rows = [outcomes[k] for k in sorted(keys) if k in outcomes]
            good = [r for r in rows if r["status"] == "ok"]
            complete = len(good) == len(keys)
            per_source[source] = dict(suite=suites[source], expected_runs=len(keys),
                                      successful_runs=len(good), observed_runs=len(rows),
                                      failures=[r.get("error") for r in rows if r["status"] != "ok"],
                                      status="ok" if complete else "incomplete")
            if complete:
                per_source[source]["metrics"] = {m: float(np.mean([r["metrics"][m] for r in good]))
                    for m in ("ap", "auroc", "precision_at_1pct", "warm_p95_seconds", "fit_seconds")}
        summaries = {}
        for group, members in [("classical", [s for s in expected if suites[s] == "classical"]),
                               ("embedding", [s for s in expected if suites[s] != "classical"]),
                               ("full", list(expected))]:
            complete = all(per_source[s]["status"] == "ok" for s in members)
            summaries[group] = dict(expected_sources=len(members),
                complete_sources=sum(per_source[s]["status"] == "ok" for s in members),
                metrics={m: float(np.mean([per_source[s]["metrics"][m] for s in members]))
                         for m in ("ap", "auroc", "precision_at_1pct", "warm_p95_seconds")}
                        if complete else None)
        result["arms"][arm] = dict(datasets=per_source, summaries=summaries)
    cpu = [r for r in ROUTES[:2] if result["arms"][r]["summaries"]["classical"]["metrics"]]
    if len(cpu) == 2:
        best = max(cpu, key=lambda r: result["arms"][r]["summaries"]["classical"]["metrics"]["ap"])
        result["fixed_pyod_reference"] = best
        for arm in ROUTES[2:5]:
            ours = result["arms"][arm]["datasets"]
            ref = result["arms"][best]["datasets"]
            sources = [s for s in expected if suites[s] == "classical"]
            if all(ours[s]["status"] == "ok" for s in sources):
                keys = set().union(*(expected[s] for s in sources))
                problems = pairing_problems(grouped[arm],grouped[best],keys,same_train=False)
                if problems:
                    result["comparisons"][arm] = dict(pairing_problems=problems)
                    continue
                delta = [ours[s]["metrics"]["ap"]-ref[s]["metrics"]["ap"] for s in sources]
                result["comparisons"][arm] = dict(classical_ap_delta=float(np.mean(delta)),
                    paired_dataset_bootstrap_95pct=paired_interval(delta),
                    wins=sum(d>0 for d in delta), losses=sum(d<0 for d in delta),
                    precision_at_1pct_delta=float(np.mean([ours[s]["metrics"]["precision_at_1pct"]-
                                                        ref[s]["metrics"]["precision_at_1pct"] for s in sources])))
    result["audit"] = audit_thresholds(result, grouped, expected)
    return result



def audit_thresholds(report, grouped, expected):
    """Numerical gates remain distinct from permissions and specialist preflight."""
    audit = {}
    density = report["arms"]["tabpfn-density/p10"]["datasets"]
    for arm in ROUTES[2:5]:
        datasets = report["arms"][arm]["datasets"]
        comparison = report["comparisons"].get(arm, {})
        gates = dict(classical_quality=False, full_quality=False,
                     matched_score_latency=False, full_coverage=False)
        item = dict(gates=gates, problems=[])
        audit[arm] = item
        required = [arm, arm+"/control", "tabpfn-density/p1", "tabpfn-density/p3",
                    "tabpfn-density/p10", "pyod-knn", "pyod-iforest"]
        gates["full_coverage"] = all(
            report["arms"][a]["summaries"]["full"]["complete_sources"] == 57 for a in required)
        item["problems"].extend(comparison.get("pairing_problems",[]))
        if "classical_ap_delta" in comparison:
            precision = comparison["precision_at_1pct_delta"]
            ci = comparison["paired_dataset_bootstrap_95pct"]
            ref = report["arms"][report["fixed_pyod_reference"]]["datasets"]
            sources = [s for s in expected if datasets[s]["suite"] == "classical"]
            pci = paired_interval([datasets[s]["metrics"]["precision_at_1pct"]-
                                   ref[s]["metrics"]["precision_at_1pct"] for s in sources])
            comparison["precision_delta_bootstrap_95pct"] = pci
            gates["classical_quality"] = bool(comparison["classical_ap_delta"] >= .02 and
                precision >= 0 and ci and ci[0] >= .02 and pci and pci[0] >= 0)
        full_ready = all(datasets[s]["status"] == density[s]["status"] == "ok" for s in expected)
        full_problems = pairing_problems(grouped[arm],grouped["tabpfn-density/p10"],
            set().union(*expected.values()),same_train=True) if full_ready else []
        item["problems"].extend(full_problems)
        if full_ready and not full_problems:
            differences = [datasets[s]["metrics"]["ap"]-density[s]["metrics"]["ap"] for s in expected]
            ci = paired_interval(differences)
            item["full_ap_delta_vs_density"] = float(np.mean(differences))
            item["full_ap_delta_bootstrap_95pct"] = ci
            gates["full_quality"] = bool(np.mean(differences) >= -.01 and ci and ci[0] >= -.01)
        control = grouped[arm+"/control"]
        observed = grouped[arm]
        matched = []
        all_keys = set().union(*expected.values())
        for key in sorted(all_keys):
            ours, cold = observed.get(key), control.get(key)
            if not ours or not cold or ours["status"] != "ok" or cold["status"] != "ok":
                continue
            try:
                for record in (ours, cold):
                    if digest(record["predictions"]) != record["predictions_sha256"]:
                        raise ValueError("Saved prediction hash mismatch")
                with prediction_arrays(ours) as a, prediction_arrays(cold) as b:
                    np.testing.assert_array_equal(a["y"], b["y"])
                    np.testing.assert_allclose(a["scores"], b["scores"], rtol=1e-5, atol=1e-6)
                for record in (ours,cold):
                    if record.get("model_assets_error") or not record.get("model_assets"):
                        raise ValueError("Actual checkpoint identity is unverified")
                identities = lambda record: [{k:v for k,v in a.items() if k != "path"} for a in record["model_assets"]]
                if identities(ours) != identities(cold):
                    raise ValueError("Control checkpoint identity mismatch")
                for field in ("hostname", "git_commit", "packages"):
                    if ours["provenance"][field] != cold["provenance"][field]:
                        raise ValueError("Control environment mismatch: " + field)
                for field in ("split", "dataset_sha256"):
                    if ours[field] != cold[field]:
                        raise ValueError("Control data mismatch: " + field)
                ignored = {"disable_reuse", "output"}
                left = {k:v for k,v in ours["provenance"]["config"].items() if k not in ignored}
                right = {k:v for k,v in cold["provenance"]["config"].items() if k not in ignored}
                if left != right:
                    raise ValueError("Control scorer configuration mismatch")
                for record in (ours, cold):
                    if record["provenance"]["git_dirty"]:
                        raise ValueError("Uncommitted benchmark source")
                om, cm = ours["metrics"], cold["metrics"]
                for metric in ("ap", "precision_at_1pct", "auroc"):
                    if abs(om[metric]-cm[metric]) > 1e-12:
                        raise ValueError("Control quality mismatch: " + metric)
                if om.get("accelerator") != cm.get("accelerator"):
                    raise ValueError("Control accelerator mismatch")
                matched.append(key)
            except (OSError, ValueError, KeyError, AssertionError, zipfile.BadZipFile) as error:
                item["problems"].append(dict(key=key, error=str(error)))
        item["matched_runs"] = len(matched)
        if len(matched) == len(all_keys):
            warm = [report["arms"][arm]["datasets"][s]["metrics"]["warm_p95_seconds"] for s in expected]
            cold = [report["arms"][arm+"/control"]["datasets"][s]["metrics"]["warm_p95_seconds"] for s in expected]
            reduction = float(1-np.mean(warm)/np.mean(cold))
            ci = paired_latency_interval(warm,cold)
            item["warm_p95_relative_reduction"] = reduction
            item["warm_p95_reduction_bootstrap_95pct"] = ci
            gates["matched_score_latency"] = bool(reduction >= .3 and ci and ci[0] >= .3)
        item["numerical_gates_met"] = all(gates.values())
        item["additional_required_evidence"] = [
            "Official density compatibility and unrelated-query sensitivity preflight",
            "Checkpoint identity/hash and permitted execution/publication scope",
            "Causilo and TabPFN comparison on identical accelerator class and batches"]
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", nargs="*")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    records = []
    for filename in args.records:
        path = Path(filename).resolve()
        record = json.loads(path.read_text())
        if record.get("status") == "ok":
            # Runner writes the prediction artifact beside its JSON record.
            record["predictions"] = str(path.with_suffix(".npz"))
        records.append(record)
    report = summarize(records)
    Path(args.output).write_text(json.dumps(report, indent=2, sort_keys=True)+"\n")


if __name__ == "__main__":
    main()
