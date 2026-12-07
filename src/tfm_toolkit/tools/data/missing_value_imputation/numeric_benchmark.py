"""Run toolkit imputers on pre-generated pinned MissBench matrices.

This consumes upstream missing.npy/true.npy without copying its mask generator.
Full comparison still requires licensed baseline runtimes and matched timing runs.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import pandas as pd

from . import MissingValueImputer
from .runtime import BACKENDS, PACKAGES, PredictorFactory, operating_point
from .metrics import columnwise_nrmse


def file_sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True,
                        help='Upstream benchmark root containing openml/<dataset>/<pattern>_0.4/')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--backend', choices=BACKENDS, required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--repeats', type=int, default=20)
    parser.add_argument('--no-weight-reuse', action='store_true')
    parser.add_argument('--pilot-pairs', type=int, help='Explicit development subset; never full coverage')
    args = parser.parse_args()
    if args.repeats < 1 or (args.pilot_pairs is not None and args.pilot_pairs < 1):
        parser.error('Repeats and pilot pairs must be positive')
    manifest_path = Path(__file__).with_name('missbench_manifest.json')
    manifest = json.loads(manifest_path.read_text())
    pairs = [(d, p) for d in manifest['datasets'] for p in manifest['patterns']]
    if args.pilot_pairs is not None:
        pairs = pairs[:args.pilot_pairs]
    args.output.mkdir(parents=True, exist_ok=False)
    revision = os.getenv('TFM_TOOLKIT_COMMIT') or subprocess.check_output(
        ['git', 'rev-parse', 'HEAD'], text=True).strip()
    run = dict(backend=args.backend, device=args.device, git_commit=revision,
               job_id=os.getenv('SLURM_JOB_ID'), seed=42, iterations=1, numeric_empty_column_prior=0.0,
               model_options=operating_point(args.backend, reuse_weights=not args.no_weight_reuse),
               manifest_sha256=file_sha256(manifest_path), repeats=args.repeats,
               expected_pairs=462, requested_pairs=len(pairs), pilot=args.pilot_pairs is not None,
               versions={p: importlib.metadata.version(p) for p in ['numpy', 'pandas'] +
                         PACKAGES[args.backend]})
    (args.output / 'run.json').write_text(json.dumps(run, indent=2) + '\n')
    factory = PredictorFactory(args.backend, device=args.device, capture_provenance=True,
                               reuse_weights=not args.no_weight_reuse)
    def synchronize():
        if args.device.startswith('cuda'):
            import torch
            torch.cuda.synchronize()
    # One cold/warm-up sweep followed by identical matrix sequences per repeat.
    completed = {}
    with (args.output / 'records.jsonl').open('w') as stream:
        for repeat in range(args.repeats + 1):
            for dataset, pattern in pairs:
                key = dataset['name'] + '/' + pattern['code']
                directory = args.data_root / 'openml' / dataset['name'] / (pattern['code'] + '_0.4')
                record = dict(pair=key, openml_id=dataset['openml_id'], repeat=repeat,
                              phase='cold_sweep' if repeat == 0 else 'warm', status='failed')
                try:
                    paths = [directory / name for name in ('missing.npy', 'true.npy')]
                    missing, truth = [np.load(p, allow_pickle=False) for p in paths]
                    mask = np.isnan(missing)
                    if (missing.ndim != 2 or missing.shape != truth.shape or not np.isfinite(truth).all()
                            or not np.array_equal(missing[~mask], truth[~mask])):
                        raise ValueError('Invalid paired matrices or observed values differ from truth')
                    record.update(input_sha256={p.name: file_sha256(p) for p in paths},
                                  shape=list(truth.shape), masked_cells=int(mask.sum()))
                    synchronize()
                    if args.device.startswith('cuda'):
                        import torch
                        torch.cuda.reset_peak_memory_stats()
                    start = time.perf_counter()
                    imputer = MissingValueImputer(factory, empty_column_values={i:0.0 for i in range(missing.shape[1])})
                    result = imputer.fit_transform(pd.DataFrame(missing))
                    synchronize()
                    elapsed = time.perf_counter() - start
                    if args.device.startswith('cuda'):
                        record['peak_cuda_allocated_bytes'] = int(torch.cuda.max_memory_allocated())
                    values = result.to_numpy()
                    preserved = np.array_equal(values[~mask], missing[~mask])
                    filled = bool(np.isfinite(values).all())
                    if not preserved or not filled:
                        raise ValueError('Observed preservation or finite-cell completion failed')
                    metric = columnwise_nrmse(truth, values, mask)
                    record.update(status='ok', seconds=elapsed, backend_provenance=imputer.provenance_,
                                  empty_prior_columns=imputer.fallback_columns_, observed_preserved=preserved,
                                  all_supported_filled=filled, **metric)
                    target = args.output / dataset['name'] / pattern['code']
                    target.mkdir(parents=True, exist_ok=True)
                    np.save(target / f'prediction-{repeat}.npy', values, allow_pickle=False)
                    completed.setdefault(key, []).append(record)
                except Exception as error:
                    record.update(error_type=type(error).__name__, error=str(error))
                stream.write(json.dumps(record) + '\n')
                stream.flush()
    complete = {k:v for k,v in completed.items() if len(v) == args.repeats + 1
                and all(r['scorable'] for r in v)}
    warm = [r['seconds'] for rows in complete.values() for r in rows if r['phase'] == 'warm']
    report = dict(completed_pairs=len(complete), expected_pairs=462, model_session=factory.statistics(),
                  full_coverage=len(complete) == 462 and args.pilot_pairs is None,
                  warm_p95_seconds=float(np.quantile(warm, .95)) if warm else None,
                  comparator_quality_delta=None, comparator_latency_delta=None,
                  adoption_success=False,
                  note='Comparator runs, paired uncertainty and remaining backend/mixed audits are required.')
    (args.output / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
