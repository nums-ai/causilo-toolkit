"""Small local Causilo regression smoke; execute only in an allocated GPU job."""

import argparse
from importlib.metadata import version
import json
import os
import subprocess
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from tfm_toolkit import Predictor
from tfm_toolkit.backends import Causilo
from . import ExactShapley


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--commit")
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID") or not torch.cuda.is_available():
        raise RuntimeError("This smoke requires an allocated CUDA Slurm job.")
    rng = np.random.default_rng(42)
    context = pd.DataFrame(rng.normal(size=(64, 3)), columns=["a", "b", "c"])
    labels = context.a * 2 + context.b * context.c
    query = pd.DataFrame([[.4, -.2, .8]], columns=context.columns)
    start = perf_counter()
    predictor = Predictor(backend=Causilo("regression", device="cuda", model_version="1.5", random_state=42))
    predictor.fit(context, labels)
    singleton = float(predictor.predict(query).iloc[0])
    repeated = predictor.predict(pd.concat([query] * 8, ignore_index=True)).to_numpy(dtype=float)
    parity_error = float(np.max(np.abs(repeated - singleton)))
    if not np.allclose(repeated, singleton, rtol=1e-5, atol=1e-6):
        raise RuntimeError(f"Batching changes prediction: max discrepancy {parity_error}")
    setup_seconds = perf_counter() - start
    explainer = ExactShapley(predictor.predict, context.iloc[:32], batch_size=256)
    explanation = explainer.explain(query)
    if not np.isclose(explanation.prediction, singleton, rtol=1e-5, atol=1e-6):
        raise RuntimeError("Full-coalition game differs from the returned prediction.")
    output = {"scope": "Causilo synthetic regression smoke only", "seed": 42,
              "job_id": os.environ["SLURM_JOB_ID"],
              "commit": args.commit or subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
              "versions": {p: version(p) for p in ("causilo", "torch", "numpy", "pandas")},
              "device": torch.cuda.get_device_name(), "setup_seconds": setup_seconds,
              "batch_parity_max_error": parity_error,
              "prediction": singleton, "game_prediction": explanation.prediction,
              "baseline": explanation.baseline, "values": explanation.values.to_dict(),
              "residual": explanation.residual, "requests": explanation.requests,
              "scored_rows": explanation.scored_rows,
              "peak_cuda_bytes": torch.cuda.max_memory_allocated()}
    with open(args.output, "w") as handle:
        json.dump(output, handle, indent=2, allow_nan=False)
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
