"""Explicit local Causilo GPU contract smoke on generated planted labels.

Not an AQuA benchmark. Run inside a GPU Studio allocation. The estimator is
provided by the caller's chosen dependency; no shared adapter is modified.
"""
import argparse
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import pandas as pd

from . import collect_oof


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    from causilo import CausiloClassifier
    from causilo.model_selection import MODEL_SOURCES
    import torch
    if not os.environ.get("SLURM_JOB_ID") or not torch.cuda.is_available():
        raise RuntimeError("Run this GPU smoke inside a Studio allocation with CUDA.")
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    checkpoint = MODEL_SOURCES["1.5", "classification"]
    if checkpoint.revision != "4ca2275bae85014a19422e8c18fcf8f24c5c14e1":
        raise RuntimeError("Unexpected Causilo checkpoint revision.")
    seed = 42
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(120, 4)), columns=list("abcd"))
    original = (X.a + X.b > 0).astype(int)
    observed = original.copy()
    planted = rng.choice(len(X), size=18, replace=False)
    observed.iloc[planted] = 1 - observed.iloc[planted]
    folds = np.arange(len(X)) % 3
    options = dict(device="cuda", n_estimators=1, random_state=seed, model_version="1.5")
    start = time.perf_counter()
    oof = collect_oof(X, observed, row_ids=[f"generated:{i}" for i in range(len(X))],
                      fold_ids=folds, classes=[0, 1],
                      estimator_factory=lambda: CausiloClassifier(**options))
    torch.cuda.synchronize()
    duration = time.perf_counter() - start
    result = {"row_ids": list(oof.row_ids), "classes": list(oof.classes),
              "fold_ids": [int(f) for f in oof.fold_ids],
              "observed_labels": observed.tolist(), "original_labels": original.tolist(),
              "probabilities": oof.probabilities.tolist(),
              "metadata": {"dataset": "generated-normal-linear-120-v1", "seed": seed,
                           "scope": "GPU contract smoke, not adoption benchmark",
                           "feature_sha256": hashlib.sha256(X.to_csv(index=False).encode()).hexdigest(),
                           "fold_sha256": hashlib.sha256(folds.tobytes()).hexdigest(),
                           "git_commit": os.environ.get("TFM_SOURCE_COMMIT") or subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                           "checkpoint_repository": checkpoint.repository,
                           "checkpoint_revision": checkpoint.revision,
                           "job_id": os.environ["SLURM_JOB_ID"], "backend": "causilo",
                           "model_options": options, "device": torch.cuda.get_device_name(),
                           "oof_seconds": duration,
                           "versions": {p: version(p) for p in ["causilo", "torch", "numpy", "pandas"]}}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["metadata"], indent=2))


if __name__ == "__main__":
    main()
