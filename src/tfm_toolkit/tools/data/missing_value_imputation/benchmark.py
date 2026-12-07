"""Small correctness/model smoke. This is not the full adoption benchmark."""
import argparse
import importlib.metadata
import json
import os
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
from . import MissingValueImputer
from .runtime import BACKENDS, PACKAGES, PredictorFactory, operating_point


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=BACKENDS, default='demo')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--checkpoint-root', type=Path)
    parser.add_argument('--no-weight-reuse', action='store_true', help='Independent-model mechanism control')
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error('--repeats must be positive')
    rng = np.random.default_rng(42)
    truth = pd.DataFrame(rng.normal(size=(80, 3)), columns=['a', 'b', 'c'])
    truth['c'] = truth.a * 2 + truth.b
    train, query = truth.iloc[:64].copy(), truth.iloc[64:].copy()
    train_mask = rng.random(train.shape) < .3
    query_mask = rng.random(query.shape) < .3
    masked_train, masked_query = train.mask(train_mask), query.mask(query_mask)
    factory = PredictorFactory(args.backend, device=args.device, checkpoint_root=args.checkpoint_root,
                               capture_provenance=True, reuse_weights=not args.no_weight_reuse)
    times, outputs = [], []
    for _ in range(args.repeats + 1):
        start = time.perf_counter()
        imputer = MissingValueImputer(factory).fit(masked_train)
        output = imputer.transform(masked_query)
        if args.device.startswith('cuda'):
            import torch
            torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
        outputs.append(output)
    output = outputs[-1]
    preserved = all(output[col][~query_mask[:, i]].equals(query[col][~query_mask[:, i]])
                    for i, col in enumerate(query))
    filled = not output.isna().any().any()
    if not preserved or not filled:
        raise RuntimeError('Preservation/completion contract failed')
    result = dict(track='synthetic_smoke_only', seed=42, backend=args.backend,
                  device=args.device, job_id=os.getenv('SLURM_JOB_ID'),
                  nums_job_id=os.getenv('NUMS_JOB_ID'), checkpoint_root=str(args.checkpoint_root),
                  model_options=operating_point(args.backend, reuse_weights=not args.no_weight_reuse),
                  model_session=factory.statistics(),
                  provenance_validation=factory.validate_provenance(),
                  git_commit=(os.getenv('TFM_TOOLKIT_COMMIT') or
                              subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()),
                  python=platform.python_version(), versions={p: importlib.metadata.version(p)
                  for p in ['numpy', 'pandas'] + PACKAGES[args.backend]},
                  config=dict(n_iter=1, train_rows=64, query_rows=16, columns=3,
                              missingness=.3, repeats=args.repeats, split='first64/rest16'),
                  observed_preserved=preserved, all_supported_filled=filled,
                  backend_provenance=imputer.provenance_,
                  cold_seconds=times[0], warm_p95_seconds=float(np.quantile(times[1:], .95)),
                  warm_seconds=times[1:], masked_rmse=float(np.sqrt(np.mean(
                      (output.to_numpy()[query_mask] - query.to_numpy()[query_mask])**2))))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    np.savez_compressed(args.output.with_suffix('.npz'), train=train.to_numpy(),
                        train_mask=train_mask, query=query.to_numpy(), query_mask=query_mask,
                        predictions=np.stack([o.to_numpy() for o in outputs]))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
