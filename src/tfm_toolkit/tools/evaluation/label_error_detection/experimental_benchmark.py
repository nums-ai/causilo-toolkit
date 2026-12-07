"""Separate experimental-channel measurements on retained, identical OOF scores.

This output is deliberately not an adoption-aggregate cell. It preserves the
v0 result and reports raw disagreement as a mechanism control. Original labels
and features are evaluator-only; the experimental detector receives (y,p).
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from . import OOFProbabilities, review_budget
from ._execution import worker_context
from ._provenance import source_commit, source_file_sha256
from .baselines import CatBoostProbabilityEstimator
from .benchmark import _metrics
from .datasets import load_aqua_dataset, grouped_oof_folds
from .downstream import evaluate_corrections
from .experimental_channel import rank_experimental_channel, FROZEN_SETTINGS
from .run_cell import _digest, _write, validate_noise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cell-directory', type=Path, required=True)
    parser.add_argument('--data-directory', type=Path, required=True)
    parser.add_argument('--noise-artifact', type=Path, required=True)
    parser.add_argument('--cpus', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    context = worker_context(args.cpus)
    from threadpoolctl import threadpool_limits
    threadpool_limits(limits=args.cpus)
    from sklearn.metrics import average_precision_score
    payload = json.loads((args.cell_directory / 'backend-oof.json').read_text())
    v0 = json.loads((args.cell_directory / 'result.json').read_text())
    noise = json.loads(args.noise_artifact.read_text())
    data = load_aqua_dataset(noise['dataset'], args.data_directory)
    observed = validate_noise(data, noise, feature_checkpoint=args.noise_artifact.with_suffix('.model.pt'),
                              inspect_checkpoint=True)
    folds = grouped_oof_folds(data.X_train, observed, n_splits=5, seed=noise['noise_manifest']['seed'])
    if (payload['row_ids'] != list(data.train_ids) or payload['observed_labels'] != observed.tolist() or
            payload['original_labels'] != data.y_train.tolist() or payload['classes'] != list(data.classes) or
            payload['fold_ids'] != list(folds) or
            v0['cache_sha256'] != source_file_sha256(args.cell_directory / 'backend-oof.json') or
            payload['metadata']['probabilities_sha256'] != _digest(payload['probabilities'])):
        raise ValueError('Experimental evaluation requires the exact original row/label/probability cache.')
    oof = OOFProbabilities(tuple(payload['row_ids']), tuple(payload['classes']),
                           np.asarray(payload['probabilities']), tuple(payload['fold_ids']))
    start = time.perf_counter()
    ranked = rank_experimental_channel(pd.Series(payload['observed_labels']),
                                       pd.DataFrame(oof.probabilities, columns=oof.classes))
    experimental_seconds = time.perf_counter() - start
    # Measure the raw control independently rather than charging channel fitting.
    start = time.perf_counter()
    p = oof.probabilities
    encoded = pd.Index(oof.classes).get_indexer(observed)
    alternative = p.copy()
    alternative[np.arange(len(p)), encoded] = -np.inf
    control_scores = np.maximum(0, alternative.max(axis=1) - p[np.arange(len(p)), encoded])
    control_seconds = time.perf_counter() - start
    planted = observed.to_numpy() != data.y_train.to_numpy()
    experimental_scores = np.empty(len(p))
    experimental_scores[ranked.queue.position] = ranked.queue.review_score
    arms = {}
    for name, scores, seconds in [('experimental_channel_v1', experimental_scores, experimental_seconds),
                                  ('raw_disagreement_control', control_scores, control_seconds)]:
        arms[name] = _metrics(planted, scores, review_budget(len(p)), seconds, average_precision_score, True)
    baseline = lambda: CatBoostProbabilityEstimator(seed=noise['noise_manifest']['seed'], cpus=args.cpus)
    correction = evaluate_corrections(data.X_train, observed, data.y_train, data.X_test, data.y_test,
                                      rankings={k: v['ranking_positions'] for k, v in arms.items()},
                                      estimator_factory=baseline, classes=data.classes)
    common_pipeline = (v0['arms']['cleanlab_self_confidence']['pipeline_seconds'] -
                       v0['arms']['cleanlab_self_confidence']['ranking_seconds'])
    for name, arm in arms.items():
        arm.update(correction[name])
        del arm['ranking_positions']
        arm['pipeline_seconds'] = common_pipeline + arm['ranking_seconds']
    _write(args.output, {'scope': 'experimental paired cache measurement; not an adoption aggregate cell',
                        'settings': dict(FROZEN_SETTINGS), 'git_commit': source_commit(),
                        'experimental_source_sha256': source_file_sha256(Path(__file__).with_name('experimental_channel.py')),
                        'cache_sha256': v0['cache_sha256'], 'dataset': noise['dataset'],
                        'backend': v0['metadata']['backend'], 'rows': len(p),
                        'review_budget': review_budget(len(p)),
                        'inference_environment': payload['metadata']['inference_environment'],
                        'mechanism': noise['noise_manifest']['mechanism'], 'nominal_rate': noise['noise_manifest']['nominal_rate'],
                        'seed': noise['noise_manifest']['seed'], 'execution_context': context,
                        'previously_inspected_cell': noise['dataset'] == 'car_evaluation',
                        'reference_v0_result_sha256': source_file_sha256(args.cell_directory / 'result.json'),
                        'arms': arms, 'diagnostics': ranked.diagnostics,
                        'pipeline_timing': 'original common OOF/preparation time plus separately measured experimental/control ranking',
                        'cold_pipeline_timing_verified': v0.get('cold_pipeline_timing_verified') is True,
                        'parent_pipeline_timing_definition': v0['pipeline_timing_definition'],
                        'goal_complete': False})
    print(json.dumps({'experimental_output': str(args.output), 'dataset': noise['dataset'],
                      'errors_per_100': {k: v['errors_per_100_reviews'] for k, v in arms.items()}}))


if __name__ == '__main__':
    main()
