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
    method_group = parser.add_mutually_exclusive_group(required=True)
    method_group.add_argument('--backend', choices=BACKENDS)
    method_group.add_argument('--comparator', choices=['tabimpute', 'matrixformer_plus'])
    parser.add_argument('--external-source', type=Path)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--checkpoint-root', type=Path, help='Explicit approved Causilo checkpoint bundle')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--repeats', type=int, default=20)
    parser.add_argument('--no-weight-reuse', action='store_true')
    parser.add_argument('--no-provenance-cache', action='store_true', help='Instrumentation overhead control')
    parser.add_argument('--kumo-precision',choices=['fp32','amp_fp16'],default='fp32')
    parser.add_argument('--kumo-compile',action='store_true',help='Experimental SDM 0.3 / torch 2.15 fullgraph compiled prediction')
    parser.add_argument('--pilot-pairs', type=int, help='Explicit development subset; never full coverage')
    parser.add_argument('--shard-count', type=int, default=1, help='Deterministic dataset shards')
    parser.add_argument('--shard-index', type=int, default=0)
    args = parser.parse_args()
    if args.kumo_precision!='fp32' and (args.backend!='kumo' or not args.device.startswith('cuda')):
        parser.error('Kumo AMP requires --backend kumo --device cuda')
    if args.kumo_compile and (args.backend!='kumo' or not args.device.startswith('cuda')):
        parser.error('Kumo compilation requires --backend kumo --device cuda')
    if args.comparator and (args.external_source is None or args.checkpoint is None):
        parser.error('Comparators require --external-source and --checkpoint')
    if args.checkpoint_root is not None and args.backend != 'causilo':
        parser.error('--checkpoint-root requires --backend causilo')
    if args.repeats < 1 or (args.pilot_pairs is not None and args.pilot_pairs < 1):
        parser.error('Repeats and pilot pairs must be positive')
    if not 1 <= args.shard_count <= 8 or not 0 <= args.shard_index < args.shard_count:
        parser.error('Require 1..8 shards and an index within that range')
    manifest_path = Path(__file__).with_name('missbench_manifest.json')
    manifest = json.loads(manifest_path.read_text())
    pairs = [(d, p) for i,d in enumerate(manifest['datasets']) if i % args.shard_count == args.shard_index
             for p in manifest['patterns']]
    if args.pilot_pairs is not None:
        pairs = pairs[:args.pilot_pairs]
    args.output.mkdir(parents=True, exist_ok=False)
    revision = os.getenv('TFM_TOOLKIT_COMMIT') or subprocess.check_output(
        ['git', 'rev-parse', 'HEAD'], text=True).strip()
    method = args.comparator or args.backend
    run = dict(cpu_affinity=sorted(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else None,
               backend=method, device=args.device, git_commit=revision,
               provenance_policy='per_prepare' if args.no_provenance_cache else 'fixed_profile_revalidated',
               job_id=os.getenv('SLURM_JOB_ID'), seed=0 if args.comparator else 42, iterations=1, numeric_empty_column_prior=0.0,
               model_options=(dict(comparator=args.comparator, seed=0) if args.comparator else
                              operating_point(args.backend, reuse_weights=not args.no_weight_reuse,
                                              kumo_precision=args.kumo_precision,kumo_compile=args.kumo_compile)),
               manifest_sha256=file_sha256(manifest_path), repeats=args.repeats,
               expected_pairs=462, requested_pairs=len(pairs), pilot=args.pilot_pairs is not None,
               shard_count=args.shard_count, shard_index=args.shard_index,
               versions={p: importlib.metadata.version(p) for p in ['numpy', 'pandas'] +
                         (['torch'] if args.comparator else PACKAGES[args.backend])})
    if args.device.startswith('cuda'):
        import torch
        torch.set_num_threads(int(os.getenv('OMP_NUM_THREADS','4')))
        torch.set_num_interop_threads(1)
        run['cpu_threads']=dict(intraop=torch.get_num_threads(),interop=torch.get_num_interop_threads())
        properties = torch.cuda.get_device_properties(torch.cuda.current_device())
        run['hardware'] = dict(name=properties.name, uuid=str(properties.uuid),
                               total_memory=properties.total_memory, cuda=torch.version.cuda)
    (args.output / 'run.json').write_text(json.dumps(run, indent=2) + '\n')
    if args.comparator:
        from .numeric_comparators import NumericComparator
        comparator = NumericComparator(args.comparator, source=args.external_source,
                                       checkpoint=args.checkpoint, device=args.device)
        factory = None
    else:
        factory = PredictorFactory(args.backend, device=args.device, capture_provenance=True,
                                   checkpoint_root=args.checkpoint_root,
                                   cache_provenance=not args.no_provenance_cache,
                                   kumo_precision=args.kumo_precision,
                                   kumo_compile=args.kumo_compile,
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
                              hardware_uuid=run.get('hardware', {}).get('uuid'),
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
                    imputer = comparator if args.comparator else MissingValueImputer(
                        factory, empty_column_values={i:0.0 for i in range(missing.shape[1])})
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
                    if args.comparator:
                        record['raw_observed_preserved'] = imputer.raw_observed_preserved_
                        record['observed_export_policy'] = 'restore_original_observed_cells'
                    target = args.output / dataset['name'] / pattern['code']
                    target.mkdir(parents=True, exist_ok=True)
                    np.save(target / f'prediction-{repeat}.npy', values, allow_pickle=False)
                    completed.setdefault(key, []).append(record)
                except Exception as error:
                    record.update(error_type=type(error).__name__, error=str(error))
                stream.write(json.dumps(record) + '\n')
                stream.flush()
    complete = {k:v for k,v in completed.items() if len(v) == args.repeats + 1}
    warm = [r['seconds'] for rows in complete.values() for r in rows if r['phase'] == 'warm']
    try:
        validation = factory.validate_provenance() if factory is not None else comparator.validate_provenance()
    except Exception as error:
        validation = dict(status='failed', error=str(error))
    report = dict(completed_pairs=len(complete), expected_pairs=462,
                  metric_scorable_pairs=sum(all(r['scorable'] for r in rows) for rows in complete.values()),
                  pairs_with_empty_mean_fallback=sorted(k for k,rows in complete.items() if any(not r['scorable'] for r in rows)),
                  provenance_validation=validation,
                  model_session=factory.statistics() if factory is not None else None,
                  full_coverage=len(complete) == 462 and args.pilot_pairs is None,
                  warm_p95_seconds=float(np.quantile(warm, .95)) if warm else None,
                  comparator_quality_delta=None, comparator_latency_delta=None,
                  adoption_success=False,
                  note='Comparator runs, paired uncertainty and remaining backend/mixed audits are required.')
    if args.kumo_compile:
        from torch._dynamo.utils import counters
        report['compiler_counters']={str(group):{str(key):value for key,value in counts.items()}
                                     for group,counts in counters.items()}
    (args.output / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
