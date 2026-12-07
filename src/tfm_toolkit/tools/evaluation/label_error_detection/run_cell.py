"""One reproducible AQuA cell, with reusable matched OOF caches.

A cell is not an adoption result. The optional SimiFeat artifact must come from
its exact pinned external execution; missing evidence keeps this cell partial.
"""
import argparse
import hashlib
import inspect
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from . import collect_oof, review_budget
from ._provenance import source_commit, source_file_sha256
from ._execution import worker_context
from ._artifact_contracts import validate_noise_recipe, validate_reference
from .baselines import CatBoostProbabilityEstimator
from .benchmark import _metrics, evaluate_cache
from .datasets import AQUA_REVISION, grouped_oof_folds, load_aqua_dataset
from .downstream import evaluate_corrections

FULL_ROWS = {'credit_fraud': 284807, 'mushrooms': 8124, 'adult': 48841,
             'dry_bean': 13611, 'compas': 6172, 'car_evaluation': 1728}
IDENTITY_FIELDS = ('dataset', 'source_sha256', 'source_rows', 'train_rows', 'test_rows',
                   'train_ids_sha256', 'test_ids_sha256', 'class_labels', 'feature_columns', 'split')


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def validate_noise(data, artifact, *, feature_checkpoint=None, inspect_checkpoint=False):
    """Reject row, source revision, split, vocabulary or corruption mismatches."""
    if artifact.get('row_ids') != list(data.train_ids):
        raise ValueError('Noise artifact source IDs must exactly match training order.')
    manifest = artifact.get('data_manifest', {})
    if any(manifest.get(k) != data.manifest.get(k) for k in IDENTITY_FIELDS):
        raise ValueError('Noise artifact source hashes, schema or outer split differ.')
    noise = artifact.get('noise_manifest', {})
    if (noise.get('aqua_revision') != AQUA_REVISION or
        noise.get('nominal_rate') not in (.05, .15) or noise.get('seed') not in (42, 43, 44) or
        noise.get('mechanism') not in ('uniform', 'class_dependent', 'asymmetric', 'instance_dependent') or
        noise.get('corruption_train_only') is not True or noise.get('test_partition_unchanged') is not True):
        raise ValueError('Noise artifact does not establish the frozen train-only protocol.')
    observed = np.asarray(artifact.get('observed_labels'))
    if (observed.shape != (len(data.y_train),) or observed.dtype.kind not in 'iu' or
            not np.isin(observed, data.classes).all()):
        raise ValueError('Observed labels must match source row count and encoded vocabulary.')
    planted = observed != data.y_train.to_numpy()
    if (noise.get('planted_count') != int(planted.sum()) or
            not np.isclose(noise.get('realized_flip_rate', -1), planted.mean())):
        raise ValueError('Recorded planted counts/rates disagree with evaluator truth.')
    validate_noise_recipe(data, artifact, feature_checkpoint=feature_checkpoint, inspect_checkpoint=inspect_checkpoint)
    return pd.Series(observed, index=data.X_train.index, name=data.y_train.name)


def _validate_simifeat(data, artifact, observed, sf, checkpoint):
    noise = artifact['noise_manifest']
    if (sf.get('aqua_revision') != AQUA_REVISION or sf.get('dataset') != data.manifest['dataset'] or
            sf.get('seed') != noise['seed'] or sf.get('row_ids') != list(data.train_ids) or
            sf.get('noise_artifact_sha256') != _digest(artifact) or
            sf.get('includes_feature_model_training') is not True):
        raise ValueError('SimiFeat artifact source/row/noise/timing provenance differs.')
    mask, seconds = np.asarray(sf.get('flagged_mask')), sf.get('pipeline_seconds')
    if (mask.shape != (len(observed),) or mask.dtype.kind != 'b' or
            not isinstance(seconds, (int, float)) or not np.isfinite(seconds) or seconds < 0):
        raise ValueError('SimiFeat needs an all-row Boolean mask and finite full pipeline time.')
    validate_reference(data, sf, checkpoint_path=checkpoint, simifeat=True, inspect_checkpoint=True)
    return mask, seconds


def _cached_oof(data, observed, folds, factory, identity, path, execution_metadata, *, cache_only=False):
    if path.exists():
        payload = json.loads(path.read_text())
        if payload.get('metadata', {}).get('cache_identity') != identity:
            raise ValueError(f'Existing cache identity differs; use a separate cell directory: {path}')
        if (payload.get('row_ids') != list(data.train_ids) or payload.get('fold_ids') != list(folds) or
                payload.get('observed_labels') != observed.tolist() or
                payload.get('original_labels') != data.y_train.tolist() or
                payload.get('classes') != list(data.classes)):
            raise ValueError('Existing OOF cache has mismatched rows, labels, classes or folds.')
        if payload["metadata"].get("probabilities_sha256") != _digest(payload["probabilities"]):
            raise ValueError("Existing cached probabilities failed their stored integrity hash.")
        return payload
    if cache_only:
        raise FileNotFoundError(f'Required retained cache is missing; inference is disabled: {path}')
    provenance = []
    start = time.perf_counter()
    oof = collect_oof(data.X_train, observed, row_ids=data.train_ids, fold_ids=folds,
                      estimator_factory=factory, classes=data.classes,
                      on_fold=lambda fold, model: provenance.append(
                          {'fold': int(fold), 'model': getattr(model, 'provenance_', {})}))
    seconds = time.perf_counter() - start
    payload = {'row_ids': list(data.train_ids), 'classes': list(data.classes),
               'fold_ids': list(folds), 'observed_labels': observed.tolist(),
               'original_labels': data.y_train.tolist(), 'probabilities': oof.probabilities.tolist(),
               'metadata': {'cache_identity': identity, 'oof_seconds': seconds,
                            'model_provenance': provenance, 'inference_environment': execution_metadata,
                            'inference_job_id': os.environ.get('SLURM_JOB_ID'),
                            'inference_request_id': os.environ.get('TFM_EXECUTION_REQUEST_ID'),
                            'inference_commit': source_commit()}}
    payload['metadata']['probabilities_sha256'] = _digest(payload['probabilities'])
    _write(path, payload)
    return payload


def execute_cell(data, artifact, *, output_directory, estimator_factory,
                 baseline_factory, downstream_factory, model_metadata,
                 simifeat_artifact=None, source_receipt=None, preparation_seconds=0.,
                 feature_checkpoint=None, simifeat_checkpoint=None, persist_result=True, cache_only=False):
    """Generate/reuse exact same-backend scores, then correct equal-budget queues.

    Original labels remain inside this evaluator. User-provided metadata and
    external artifacts need independent source review; shape checks are not
    provenance certification. Source permission is not inferred from a schema.
    """
    start = time.perf_counter()
    directory = Path(output_directory)
    observed = validate_noise(data, artifact, feature_checkpoint=feature_checkpoint, inspect_checkpoint=True)
    noise = artifact['noise_manifest']
    checked_sf = (_validate_simifeat(data, artifact, observed, simifeat_artifact, simifeat_checkpoint)
                  if simifeat_artifact is not None else None)
    fold_start = time.perf_counter()
    folds = grouped_oof_folds(data.X_train, observed, n_splits=5, seed=noise['seed'])
    fold_seconds = time.perf_counter() - fold_start
    test_before = _digest({'features': data.X_test.to_json(orient='split'), 'labels': data.y_test.tolist()})
    source_identity = {k: data.manifest[k] for k in IDENTITY_FIELDS}
    semantic_model = {k: v for k, v in model_metadata.items() if k in ('backend', 'model_version', 'execution_mode', 'checkpoint_identity', 'runtime_versions')}
    probe = estimator_factory()
    estimator_source = inspect.getsourcefile(type(probe))
    implementation = {'estimator_class': type(probe).__module__ + '.' + type(probe).__qualname__,
                      'estimator_source_sha256': source_file_sha256(estimator_source) if estimator_source else None,
                      'collector_source_sha256': hashlib.sha256(inspect.getsource(collect_oof).encode()).hexdigest()}
    del probe
    identity = {'data': source_identity, 'observed_labels_sha256': _digest(observed.tolist()), 'folds': list(folds),
                'inference_implementation': implementation,
                'features_sha256': hashlib.sha256(data.X_train.to_csv(index=False).encode()).hexdigest(),
                'model': semantic_model,
                'versions': {p: version(p) for p in ('numpy', 'pandas', 'scikit-learn')}}
    cache_path = directory / 'backend-oof.json'
    cache_reused = cache_path.exists()
    inference_metadata = dict(model_metadata, pipeline_preparation_seconds=preparation_seconds + fold_seconds)
    payload = _cached_oof(data, observed, folds, estimator_factory, identity, cache_path, inference_metadata,
                          cache_only=cache_only)
    def retained_preparation(cache):
        seconds = cache['metadata'].get('inference_environment', {}).get('pipeline_preparation_seconds')
        return seconds if isinstance(seconds, (int, float)) and np.isfinite(seconds) and seconds >= 0 else None
    original_preparation = retained_preparation(payload)
    result = evaluate_cache(cache_path, include_full_rankings=True)
    for arm in result['arms'].values():
        arm['pipeline_seconds'] = ((original_preparation if original_preparation is not None else preparation_seconds + fold_seconds)
                                   + payload['metadata']['oof_seconds'] + arm['ranking_seconds'])
    baseline_identity = dict(identity, model={'backend': 'catboost', 'version': '1.2.8',
                                             'seed': noise['seed'], 'iterations': 300,
                                             'depth': 6, 'learning_rate': .05, 'device': 'cpu'})
    baseline_path = directory / 'catboost-oof.json'
    baseline_probe = baseline_factory()
    baseline_file = inspect.getsourcefile(type(baseline_probe))
    baseline_identity['inference_implementation'] = dict(implementation,
        estimator_class=type(baseline_probe).__module__ + '.' + type(baseline_probe).__qualname__,
        estimator_source_sha256=source_file_sha256(baseline_file) if baseline_file else None)
    baseline_identity['model']['cpus'] = getattr(baseline_probe, 'cpus', model_metadata.get('cpus'))
    del baseline_probe
    baseline = _cached_oof(data, observed, folds, baseline_factory, baseline_identity, baseline_path,
                           {'backend': 'catboost', 'device': 'cpu', 'cpus': model_metadata.get('cpus'),
                            'job_id': model_metadata.get('job_id'), 'request_id': model_metadata.get('request_id'),
                            'pipeline_preparation_seconds': preparation_seconds + fold_seconds}, cache_only=cache_only)
    original_baseline_preparation = retained_preparation(baseline)
    comparison = evaluate_cache(baseline_path, include_full_rankings=True)
    independent = comparison['arms']['cleanlab_confident_learning_self_confidence']
    independent['pipeline_seconds'] = ((original_baseline_preparation if original_baseline_preparation is not None else preparation_seconds + fold_seconds)
                                       + baseline['metadata']['oof_seconds'] + independent['ranking_seconds'])
    result['arms']['catboost_cleanlab'] = independent
    missing = ['AQuA SimiFeat']
    if simifeat_artifact is not None:
        from sklearn.metrics import average_precision_score
        sf = simifeat_artifact
        mask, seconds = checked_sf
        scores = mask.astype(float)
        result['arms']['aqua_simifeat'] = _metrics(
            observed.to_numpy() != data.y_train.to_numpy(), scores, review_budget(len(observed)),
            0., average_precision_score, True)
        result['arms']['aqua_simifeat']['pipeline_seconds'] = seconds
        result['arms']['aqua_simifeat']['artifact_sha256'] = _digest(sf)
        result['arms']['aqua_simifeat']['exact_recipe_verified'] = True
        result['arms']['aqua_simifeat']['provenance'] = {k: v for k, v in sf.items() if k not in ('flagged_mask', 'row_ids')}
        missing = []
    rankings = {name: arm['ranking_positions'] for name, arm in result['arms'].items()}
    downstream = evaluate_corrections(data.X_train, observed, data.y_train, data.X_test, data.y_test,
                                      rankings=rankings, estimator_factory=downstream_factory, classes=data.classes)
    for name, arm in result['arms'].items():
        arm.update(downstream[name])
        del arm['ranking_positions']
    if test_before != _digest({'features': data.X_test.to_json(orient='split'), 'labels': data.y_test.tolist()}):
        raise RuntimeError('Held-out test changed during cell evaluation.')
    # Counts alone do not establish provenance or permission. A separate frozen
    # source receipt must match every source hash and authorize this use.
    full = (data.manifest['source_rows'] == FULL_ROWS.get(data.manifest['dataset']) and
            source_receipt is not None and source_receipt.get('source_sha256') == data.manifest['source_sha256'] and
            source_receipt.get('permitted_use') == 'research_benchmark' and
            bool(source_receipt.get('provenance_urls')) and bool(source_receipt.get('terms_evidence')))
    if not full:
        missing.append('full-source revision/permission verification')
    timing_verified = original_preparation is not None and original_baseline_preparation is not None
    if not timing_verified:
        missing.append('original cold source/fold preparation timing')
    result.update(scope='one_aqua_cell', adoption_gate='requires_complete_aggregate_and_audit',
                  cell_status='measured' if not missing else 'partial', missing=missing,
                  full_dataset_coverage=bool(full), noise_recipe_verified=True, corruption_train_only=True, test_partition_unchanged=True,
                  references={name: downstream[name] for name in ('reference_noisy', 'reference_original')},
                  metadata=dict(model_metadata, dataset=data.manifest['dataset'], mechanism=noise['mechanism'],
                                nominal_rate=noise['nominal_rate'], seed=noise['seed'],
                                manifest_sha256=_digest(source_identity), split_sha256=_digest(list(folds)),
                                oof_cache_sha256=result['cache_sha256'], noise_artifact_sha256=_digest(artifact),
                                source_receipt_sha256=_digest(source_receipt) if source_receipt else None,
                                git_commit=source_commit(), evaluation_source_sha256=source_file_sha256(__file__),
                                inference_provenance=payload['metadata'], oof_cache_reused=cache_reused),
                  fold_preparation_seconds=fold_seconds,
                  cold_pipeline_timing_verified=timing_verified,
                  pipeline_timing_definition='source preparation + fold preparation + original OOF generation + ranking; environment setup, serialization and evaluator AP excluded',
                  complete_cell_wall_seconds=time.perf_counter() - start)
    original_environment = payload['metadata'].get('inference_environment', {})
    result['metadata']['evaluation_environment'] = model_metadata
    result['metadata']['inference_environment'] = original_environment
    result['metadata']['job_id'] = payload['metadata'].get('inference_job_id') or original_environment.get('job_id')
    result['metadata']['hardware_device'] = original_environment.get('hardware_device')
    if persist_result:
        _write(directory / 'result.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--data-directory', type=Path, required=True)
    parser.add_argument('--noise-artifact', type=Path, required=True)
    parser.add_argument('--backend', choices=['causilo', 'kumo_tabular', 'tabpfn'], required=True)
    parser.add_argument('--device', choices=['cpu', 'cuda:0'], required=True)
    parser.add_argument('--cpus', type=int, required=True)
    parser.add_argument('--checkpoint-path', type=Path)
    parser.add_argument('--simifeat-artifact', type=Path)
    parser.add_argument('--source-receipt', type=Path)
    parser.add_argument('--output-directory', type=Path, required=True)
    args = parser.parse_args()
    context = worker_context(args.cpus)
    import torch
    torch.set_num_threads(args.cpus)
    from threadpoolctl import threadpool_limits
    threadpool_limits(limits=args.cpus)
    start = time.perf_counter()
    from tfm_toolkit.backends.probabilities import (
        CausiloProbabilityEstimator, KumoProbabilityEstimator, TabPFNProbabilityEstimator,
    )
    data = load_aqua_dataset(args.dataset, args.data_directory)
    artifact = json.loads(args.noise_artifact.read_text())
    seed = artifact['noise_manifest']['seed']
    options = dict(device=args.device, seed=seed, n_estimators=8)
    implementations = {'causilo': (CausiloProbabilityEstimator, '1.5.1'),
                       'kumo_tabular': (KumoProbabilityEstimator, '0.3.0'),
                       'tabpfn': (TabPFNProbabilityEstimator, '10.3.0')}
    cls, package_version = implementations[args.backend]
    from tfm_toolkit.backends import probabilities as pins
    checkpoints = {'causilo': {'repository': 'nums-ai/causilo-1.5', 'revision': pins.CAUSILO_REVISION},
                   'kumo_tabular': {'revision': pins.KUMO_REVISION, 'sha256': pins.KUMO_SHA256, 'config_sha256': pins.KUMO_CONFIG_SHA256},
                   'tabpfn': {'revision': pins.TABPFN_REVISION, 'sha256': pins.TABPFN_SHA256}}
    if args.backend == 'tabpfn':
        if args.checkpoint_path is None:
            parser.error('TabPFN requires its prepared approved checkpoint path.')
        options['checkpoint_path'] = args.checkpoint_path
    factory = lambda: cls(**options)
    baseline = lambda: CatBoostProbabilityEstimator(seed=seed, cpus=args.cpus)
    metadata = {'backend': args.backend, 'model_version': package_version,
                'execution_mode': dict(options, checkpoint_path=str(args.checkpoint_path)) if args.checkpoint_path else options,
                'device': args.device, 'hardware_device': (torch.cuda.get_device_name(0) if args.device == 'cuda:0' else 'cpu'),
                'runtime_versions': {'torch': version('torch')}, 'checkpoint_identity': checkpoints[args.backend],
                'cpus': args.cpus, 'job_id': context['job_id'],
                'request_id': context.get('request_id'), 'execution_context': context}
    result = execute_cell(data, artifact, output_directory=args.output_directory,
                          estimator_factory=factory, baseline_factory=baseline, downstream_factory=baseline,
                          model_metadata=metadata,
                          simifeat_artifact=json.loads(args.simifeat_artifact.read_text()) if args.simifeat_artifact else None,
                          feature_checkpoint=args.noise_artifact.with_suffix('.model.pt'),
                          simifeat_checkpoint=args.simifeat_artifact.with_suffix('.model.pt') if args.simifeat_artifact else None,
                          source_receipt=json.loads(args.source_receipt.read_text()) if args.source_receipt else None,
                          preparation_seconds=time.perf_counter() - start)
    print(json.dumps({'cell_status': result['cell_status'], 'missing': result['missing']}))


if __name__ == '__main__':
    main()
