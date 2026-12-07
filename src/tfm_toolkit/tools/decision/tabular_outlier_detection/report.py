"""Audit full coverage and compare saved predictions without model inference."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from .benchmark import MANIFEST, digest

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
    for record in records:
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
        if comparison:
            precision = comparison["precision_at_1pct_delta"]
            ci = comparison["paired_dataset_bootstrap_95pct"]
            ref = report["arms"][report["fixed_pyod_reference"]]["datasets"]
            sources = [s for s in expected if datasets[s]["suite"] == "classical"]
            pci = paired_interval([datasets[s]["metrics"]["precision_at_1pct"]-
                                   ref[s]["metrics"]["precision_at_1pct"] for s in sources])
            comparison["precision_delta_bootstrap_95pct"] = pci
            gates["classical_quality"] = bool(comparison["classical_ap_delta"] >= .02 and
                precision >= 0 and ci and ci[0] >= .02 and pci and pci[0] >= 0)
        if all(datasets[s]["status"] == density[s]["status"] == "ok" for s in expected):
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
                with np.load(ours["predictions"], allow_pickle=False) as a, np.load(cold["predictions"], allow_pickle=False) as b:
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
            except (OSError, ValueError, KeyError, AssertionError) as error:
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
