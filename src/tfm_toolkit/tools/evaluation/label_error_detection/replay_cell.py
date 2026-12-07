"""Reuse retained OOF predictions and measure missing correction arms remotely.

Inputs are private copies of retained artifacts, never downloaded from a mirror.
Cache identities remain strict. No provider inference is requested by this CLI.
"""
import argparse
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path

from ._execution import worker_context
from .baselines import CatBoostProbabilityEstimator
from .datasets import load_aqua_dataset
from .run_cell import execute_cell, _write


def restore_verified_cold_timing(result, retained):
    """Restore checked preparation/OOF components without promoting partial evidence.

    Ranking is measured anew. SimiFeat always keeps its newly validated
    artifact's own timing and source job, independent of the backend cache.
    """
    if retained is None or retained.get('cold_pipeline_timing_verified') is not True:
        return False
    updates = {}
    for name, arm in result['arms'].items():
        if name == 'aqua_simifeat':
            continue
        old = retained.get('arms', {}).get(name, {})
        values = [old.get('pipeline_seconds'), old.get('ranking_seconds')]
        if any(not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v) for v in values):
            return False
        pipeline, ranking = values
        if not 0 <= ranking <= pipeline:
            return False
        updates[name] = pipeline - ranking + arm['ranking_seconds']
    for name, seconds in updates.items():
        result['arms'][name]['pipeline_seconds'] = seconds
        result['arms'][name]['pipeline_timing_source_job'] = (retained['metadata'].get('job_id') or
            retained['metadata'].get('inference_environment', {}).get('request_id'))
    if 'aqua_simifeat' in result['arms']:
        sf = result['arms']['aqua_simifeat']
        sf['pipeline_timing_source_job'] = sf['provenance'].get('job_id') or sf['provenance'].get('request_id')
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-directory', type=Path, required=True)
    parser.add_argument('--noise-artifact', type=Path, required=True)
    parser.add_argument('--simifeat-artifact', type=Path, required=True)
    parser.add_argument('--source-receipt', type=Path, required=True)
    parser.add_argument('--cell-directory', type=Path, required=True)
    parser.add_argument('--cpus', type=int, required=True)
    parser.add_argument('--allow-incomplete-cold-timing', action='store_true',
                        help='Recover quality after a failed run, retaining an explicit partial timing status.')
    args = parser.parse_args()
    context = worker_context(args.cpus)
    import torch
    from threadpoolctl import threadpool_limits
    torch.set_num_threads(args.cpus)
    threadpool_limits(limits=args.cpus)
    payloads = {}
    for name in ('backend-oof.json', 'catboost-oof.json'):
        path = args.cell_directory / name
        if not path.is_file():
            parser.error('Both retained OOF caches must exist; this command never regenerates them.')
        payloads[name] = json.loads(path.read_text())
    original = payloads['backend-oof.json']['metadata']['inference_environment']
    retained_path = args.cell_directory / 'result.json'
    retained = json.loads(retained_path.read_text()) if retained_path.exists() else None
    if (retained is None or retained.get('cold_pipeline_timing_verified') is not True) and not args.allow_incomplete_cold_timing:
        parser.error('Explicitly verified cold timing is missing; allow partial recovery or provide reviewed evidence.')
    if retained is not None and retained['cache_sha256'] != hashlib.sha256((args.cell_directory / 'backend-oof.json').read_bytes()).hexdigest():
        parser.error('Retained cold-run result is not bound to this exact OOF cache.')
    metadata = dict(original, device='cpu', cpus=args.cpus, job_id=context['job_id'],
                    request_id=context.get('request_id'), execution_context=context,
                    hardware_device='cpu evaluation; original inference device retained separately')
    if original['runtime_versions']['torch'] != version('torch'):
        parser.error('Replay requires the recorded Torch version for unchanged cache identity.')
    from tfm_toolkit.backends.probabilities import CausiloProbabilityEstimator, KumoProbabilityEstimator
    providers = {'causilo': CausiloProbabilityEstimator, 'kumo_tabular': KumoProbabilityEstimator}
    if original['backend'] not in providers:
        parser.error('Replay currently supports retained Causilo/Kumo cells only.')
    factory = lambda: providers[original['backend']](**original['execution_mode'])
    baseline_cpus = payloads['catboost-oof.json']['metadata']['cache_identity']['model'].get('cpus')
    if not isinstance(baseline_cpus, int) or not 1 <= baseline_cpus <= 13:
        parser.error('Original baseline CPU count must be recorded; do not silently rewrite legacy cache identities.')
    noise = json.loads(args.noise_artifact.read_text())
    seed = noise['noise_manifest']['seed']
    # The original-count factory is used only for cache identity, never fitting.
    baseline = lambda: CatBoostProbabilityEstimator(seed=seed, cpus=baseline_cpus)
    downstream = lambda: CatBoostProbabilityEstimator(seed=seed, cpus=args.cpus)
    data = load_aqua_dataset(noise['dataset'], args.data_directory)
    result = execute_cell(data, noise, output_directory=args.cell_directory,
                          estimator_factory=factory, baseline_factory=baseline,
                          downstream_factory=downstream, model_metadata=metadata,
                          simifeat_artifact=json.loads(args.simifeat_artifact.read_text()),
                          feature_checkpoint=args.noise_artifact.with_suffix('.model.pt'),
                          simifeat_checkpoint=args.simifeat_artifact.with_suffix('.model.pt'),
                          source_receipt=json.loads(args.source_receipt.read_text()), persist_result=False, cache_only=True)
    if restore_verified_cold_timing(result, retained):
        result['cold_pipeline_timing_verified'] = True
        result['missing'] = [m for m in result['missing'] if m != 'original cold source/fold preparation timing']
        result['cell_status'] = 'partial' if result['missing'] else 'measured'
        result['pipeline_timing_definition'] = ('verified original preparation/OOF components plus newly measured ranking; '
                                               'SimiFeat validated artifact pipeline; corrections measured in replay job')
    else:
        if not args.allow_incomplete_cold_timing:
            parser.error('Retained cold timing components are invalid.')
        result['cell_status'] = 'partial'
        result['cold_pipeline_timing_verified'] = False
        if 'original cold source/fold preparation timing' not in result['missing']:
            result['missing'].append('original cold source/fold preparation timing')
        result['pipeline_timing_definition'] = ('partial reconstruction: original OOF time plus replay fold preparation/ranking; '
                                               'original source preparation time was not retained; not full cold pipeline latency')
    _write(retained_path, result)
    print(json.dumps({'cell_status': result['cell_status'], 'missing': result['missing'],
                      'original_inference_job': result['metadata']['job_id'], 'evaluation_job': context['job_id']}))


if __name__ == '__main__':
    main()
