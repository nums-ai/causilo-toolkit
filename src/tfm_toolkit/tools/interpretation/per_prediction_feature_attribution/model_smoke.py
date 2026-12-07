"""Small local Causilo regression smoke; execute only in an allocated GPU job."""

import argparse
import hashlib
from importlib.metadata import version
import json
import os
import subprocess
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from tfm_toolkit import Predictor
from tfm_toolkit.backends import Causilo
from . import ExactShapley, validate_batch_game
from .execution import verify_source, execution_identity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--commit")
    parser.add_argument("--source-sha256")
    parser.add_argument("--execution-id")
    args = parser.parse_args()
    commit = args.commit or subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    source = verify_source(commit, args.source_sha256)
    probe = {"cuda_available": torch.cuda.is_available(), "cuda_device_count": torch.cuda.device_count(),
             "torch_version": torch.__version__, "torch_cuda_version": torch.version.cuda,
             "slurm_identity_present": bool(os.environ.get("SLURM_JOB_ID")),
             "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}
    print(json.dumps({"runtime_probe": probe}), flush=True)
    execution = execution_identity("studio", args.execution_id)
    if not probe["cuda_available"]:
        Path(args.output).write_text(json.dumps({"status": "setup_failed", "source": source,
                                               **execution, "runtime_probe": probe}, indent=2))
        raise RuntimeError("Allocated Studio runtime has no accessible CUDA device.")
    rng = np.random.default_rng(42)
    context = pd.DataFrame(rng.normal(size=(64, 3)), columns=["a", "b", "c"])
    labels = context.a * 2 + context.b * context.c
    query = pd.DataFrame([[.4, -.2, .8]], columns=context.columns)
    start = perf_counter()
    predictor = Predictor(backend=Causilo("regression", device="cuda", model_version="1.5", random_state=42))
    predictor.fit(context, labels)
    singleton = float(predictor.predict(query).iloc[0])
    setup_seconds = perf_counter() - start
    repeated = predictor.predict(pd.concat([query] * 8, ignore_index=True)).to_numpy(dtype=float)
    parity_error = float(np.max(np.abs(repeated - singleton)))
    if not np.allclose(repeated, singleton, rtol=1e-5, atol=1e-6):
        raise RuntimeError(f"Batching changes prediction: max discrepancy {parity_error}")
    game_parity = validate_batch_game(predictor.predict, context.iloc[:32], query, batch_size=256)
    if not game_parity["passed"]:
        raise RuntimeError(f"Mixed-mask batching changes the game: {game_parity['max_absolute_error']}")
    explainer = ExactShapley(predictor.predict, context.iloc[:32], batch_size=256)
    explanation = explainer.explain(query)
    if not np.isclose(explanation.prediction, singleton, rtol=1e-5, atol=1e-6):
        raise RuntimeError("Full-coalition game differs from the returned prediction.")
    revision = "4ca2275bae85014a19422e8c18fcf8f24c5c14e1"
    from huggingface_hub import try_to_load_from_cache
    checkpoints = {}
    for filename in ("regressor/config.json", "regressor/model.safetensors"):
        cached = try_to_load_from_cache("nums-ai/causilo-1.5", filename, revision=revision)
        if not isinstance(cached, str):
            raise RuntimeError(f"Cannot verify pinned model artifact: {filename}")
        digest = hashlib.sha256()
        with open(cached, "rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        checkpoints[filename] = {"sha256": digest.hexdigest(), "bytes": Path(cached).stat().st_size}
    output = {"scope": "Causilo synthetic regression smoke only", "seed": 42,
              "checkpoint_revision": revision, "checkpoint_files": checkpoints,
              **execution, "source": source,
              "runtime_probe": probe,
              "commit": source["commit"],
              "versions": {p: version(p) for p in ("causilo", "torch", "numpy", "pandas")},
              "device": torch.cuda.get_device_name(), "setup_seconds": setup_seconds,
              "batch_parity_max_error": parity_error,
              "game_parity": game_parity,
              "prediction": singleton, "game_prediction": explanation.prediction,
              "baseline": explanation.baseline, "values": explanation.values.to_dict(),
              "coalition_values": list(explanation.coalition_values),
              "residual": explanation.residual, "requests": explanation.requests,
              "scored_rows": explanation.scored_rows,
              "peak_cuda_bytes": torch.cuda.max_memory_allocated()}
    with open(args.output, "w") as handle:
        json.dump(output, handle, indent=2, allow_nan=False)
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
