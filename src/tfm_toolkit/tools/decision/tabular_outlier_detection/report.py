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


def summarize(records):
    manifest = json.loads(MANIFEST.read_text())
    expected = defaultdict(set)
    suites = {}
    for entry in manifest["files"]:
        suites[entry["source"]] = entry["suite"]
        for seed in entry["seeds"]:
            expected[entry["source"]].add((entry["path"], seed))
    grouped = defaultdict(dict)
    excluded = []
    for record in records:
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
        if key in grouped[arm]:
            raise ValueError(f"Duplicate outcome for {arm} {key}; select one frozen configuration")
        if key not in expected.get(record.get("source"), set()):
            excluded.append(dict(arm=arm, key=key, error=record.get("error")))
        else:
            grouped[arm][key] = record
    arms = list(ROUTES[:-1]) + ["tabpfn-density/p1", "tabpfn-density/p3", "tabpfn-density/p10"]
    arms += [r+"/control" for r in ROUTES if r.endswith("residual")]
    result = dict(manifest_sha256=digest(MANIFEST), excluded=excluded, arms={}, comparisons={},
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
    # This report deliberately cannot certify success until the full quality,
    # matched-score latency, specialist frontier, and permissions audit are done.
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", nargs="*")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    report = summarize([json.loads(Path(p).read_text()) for p in args.records])
    Path(args.output).write_text(json.dumps(report, indent=2, sort_keys=True)+"\n")


if __name__ == "__main__":
    main()
