"""Evaluate fidelity from saved exact game values without invoking a backend.

Replay times and lookup counts are deliberately omitted. They cannot measure
interactive latency or requests/scored rows of the original fitted predictor.
"""

import argparse
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import _exact_values
from .benchmark import BUDGETS, metrics, run_method


def replay_table(table, *, seeds=(42,), budgets=BUDGETS,
                 methods=("permutation", "no_reuse", "shap_game", "shapiq")):
    values = np.asarray(table, dtype=float)
    size = len(values)
    if values.ndim != 1 or size < 2 or size & (size - 1) or size > 1024 or not np.isfinite(values).all():
        raise ValueError("Expected finite complete subset values for 1..10 original features.")
    n = size.bit_length() - 1
    oracle = _exact_values(values, n)
    columns = [f"coalition_indicator_{j}" for j in range(n)]
    background = pd.DataFrame(np.zeros((1, n)), columns=columns)
    query = pd.DataFrame(np.ones((1, n)), columns=columns)

    def lookup(frame):
        bits = frame.to_numpy(dtype=float)
        if not np.isin(bits, [0., 1.]).all():
            raise ValueError("Replay accepts only exact coalition indicators.")
        positions = bits.astype(np.int64) @ (1 << np.arange(n))
        return pd.Series(values[positions], index=frame.index)

    records = []
    for method in methods:
        for budget in budgets:
            for seed in seeds:
                phi, baseline, _, _, _ = run_method(lookup, background, query,
                                                     method, budget, 1024, seed)
                records.append({"method": method, "budget": budget, "seed": seed,
                                "values": np.asarray(phi).tolist(), "baseline": baseline,
                                **metrics(phi, oracle, float(values[-1]), baseline)})
    return {"original_features": n, "oracle_values": oracle.tolist(),
            "baseline": float(values[0]), "prediction": float(values[-1]), "records": records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    args = parser.parse_args()
    if Path(args.output).exists():
        parser.error("Output exists; use a new path to preserve evidence")
    for package, required in (("shap", "0.54.1"), ("shapiq", "1.9.0")):
        if version(package) != required:
            raise RuntimeError(f"Expected {package}=={required}")
    source = json.loads(Path(args.input).read_text())
    rows = source.get("queries", [source])
    results, unscored = [], []
    for row in rows:
        if row.get("coalition_values") is None:
            unscored.append({"dataset": row.get("dataset"), "query": row.get("query"),
                             "reason": "no_saved_complete_subset_table"})
            continue
        result = replay_table(row["coalition_values"], seeds=args.seeds)
        saved = row.get("oracle_values", row.get("values"))
        if isinstance(saved, dict):
            saved = list(saved.values())
        if saved is not None and not np.allclose(result["oracle_values"], saved, rtol=1e-10, atol=1e-12):
            raise ValueError("Saved attribution vector does not match saved exact game values.")
        results.append({"dataset": row.get("dataset"), "query": row.get("query"), **result})
    output = {"scope": "saved-game fidelity replay only; no live latency or inference cost claim",
              "source": str(Path(args.input).resolve()), "source_commit": source.get("commit"),
              "source_job_id": source.get("job_id"), "results": results, "unscored": unscored,
              "versions": {p: version(p) for p in ("numpy", "pandas", "shap", "shapiq")}}
    Path(args.output).write_text(json.dumps(output, indent=2, allow_nan=False))
    print(f"Replayed {len(results)} complete games; retained {len(unscored)} unscored cases")


if __name__ == "__main__":
    main()
