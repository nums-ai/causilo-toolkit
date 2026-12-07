"""Strict coverage and synthetic adoption checks for completed benchmark runs.

This checks measured result records, not correctness of their provenance.
Retain source caches, downstream artifacts, and adjudication evidence for review.
"""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np

from . import review_budget

DATASETS = ('credit_fraud', 'mushrooms', 'adult', 'dry_bean', 'compas', 'car_evaluation')
MECHANISMS = ('uniform', 'class_dependent', 'asymmetric', 'instance_dependent')
BACKENDS = ('causilo', 'kumo_tabular', 'tabpfn')
COMPARATORS = ('cleanlab_self_confidence', 'cleanlab_normalized_margin',
               'cleanlab_confident_learning_self_confidence', 'catboost_cleanlab', 'aqua_simifeat')
SEEDS = (42, 43, 44)


def aggregate(records: list[dict]) -> dict:
    expected = set(product(BACKENDS, DATASETS, MECHANISMS, (.05, .15), SEEDS))
    seen, invalid, repeated = {}, [], []
    for record in records:
        metadata = record.get('metadata', {})
        key = tuple(metadata.get(k) for k in ('backend', 'dataset', 'mechanism', 'nominal_rate', 'seed'))
        if key not in expected:
            invalid.append({'key': key, 'reason': 'outside frozen protocol'})
            continue
        if key in seen:
            repeated.append(key)
            continue
        seen[key] = record
    missing = sorted(expected - set(seen))
    backend_results = {}
    for backend in BACKENDS:
        runs = [(k, r) for k, r in seen.items() if k[0] == backend]
        errors = []
        for key, run in runs:
            arms = run.get('arms', {})
            n = run.get('rows', 0)
            if not isinstance(n, int) or n < 1 or run.get('review_budget') != review_budget(n):
                errors.append({'key': key, 'reason': 'wrong review budget or row count'})
                continue
            for arm_name in ('candidate', *COMPARATORS):
                arm = arms.get(arm_name, {})
                required = ('errors_per_100_reviews', 'injected_error_ap', 'review_coverage',
                            'downstream_log_loss', 'pipeline_seconds')
                if any(not isinstance(arm.get(m), (int, float)) or not np.isfinite(arm[m]) for m in required):
                    errors.append({'key': key, 'arm': arm_name, 'reason': 'missing finite measurements'})
                    continue
                if (not 0 <= arm['errors_per_100_reviews'] <= 100 or
                    not 0 <= arm['injected_error_ap'] <= 1 or
                    not np.isclose(arm['review_coverage'], run['review_budget'] / n) or
                    arm['downstream_log_loss'] < 0 or arm['pipeline_seconds'] < 0):
                    errors.append({'key': key, 'arm': arm_name, 'reason': 'invalid metric range/coverage'})
            for m in ('manifest_sha256', 'split_sha256', 'oof_cache_sha256', 'model_version', 'execution_mode', 'git_commit'):
                if not run.get('metadata', {}).get(m):
                    errors.append({'key': key, 'reason': f'missing provenance {m}'})
            if run.get('noise_recipe_verified') is not True:
                errors.append({'key': key, 'reason': 'exact noise recipe/replay verification missing'})
            if run.get('cold_pipeline_timing_verified') is not True:
                errors.append({'key': key, 'reason': 'original cold pipeline timing incomplete'})
            if arms.get('aqua_simifeat', {}).get('exact_recipe_verified') is not True:
                errors.append({'key': key, 'reason': 'exact SimiFeat recipe verification missing'})
            if run.get('full_dataset_coverage') is not True:
                errors.append({'key': key, 'reason': 'full-source revision/permission verification missing'})
            if not run.get('test_partition_unchanged') or not run.get('corruption_train_only'):
                errors.append({'key': key, 'reason': 'missing outer-partition integrity evidence'})
        complete = not any(k[0] == backend for k in missing) and not errors and not repeated
        if not complete:
            backend_results[backend] = {'status': 'incomplete', 'measured_cells': len(runs),
                                        'required_cells': len(DATASETS) * len(MECHANISMS) * 2 * len(SEEDS),
                                        'invalid_measurements': errors}
            continue
        # Every dataset has identical mechanism/rate/repetition coverage, so
        # this equal-cell mean also gives datasets equal aggregate weight.
        pooled = {a: float(np.mean([r['arms'][a]['errors_per_100_reviews'] for _, r in runs]))
                  for a in COMPARATORS}
        comparator = max(COMPARATORS, key=lambda a: pooled[a])
        gains = []
        by_dataset = {}
        relative_losses = []
        for dataset in DATASETS:
            data_runs = [r for k, r in runs if k[1] == dataset]
            gain = float(np.mean([r['arms']['candidate']['errors_per_100_reviews'] -
                                  r['arms'][comparator]['errors_per_100_reviews'] for r in data_runs]))
            by_dataset[dataset] = gain
            gains.append(gain)
            for r in data_runs:
                base = r['arms'][comparator]['downstream_log_loss']
                loss = r['arms']['candidate']['downstream_log_loss']
                relative_losses.append((loss - base) / base if base > 0 else (0 if loss == 0 else float('inf')))
        rng = np.random.default_rng(42)
        resampled = np.asarray(gains)[rng.integers(0, len(gains), size=(10000, len(gains)))].mean(axis=1)
        lower, upper = np.quantile(resampled, [.025, .975])
        checks = {'gain_at_least_5': np.mean(gains) >= 5,
                  'paired_gain_positive_95pct_lower_bound': lower > 0,
                  'improved_on_at_least_4_datasets': sum(g > 0 for g in gains) >= 4,
                  'no_cell_loss_degradation_over_1pct': max(relative_losses) <= .01}
        backend_results[backend] = {'status': 'pass' if all(checks.values()) else 'fail',
                                    'fixed_comparator': comparator, 'comparator_pooled_precision': pooled,
                                    'dataset_gain_errors_per_100_reviews': by_dataset,
                                    'mean_gain': float(np.mean(gains)),
                                    'dataset_paired_95pct_bootstrap_interval': [float(lower), float(upper)],
                                    'max_relative_downstream_loss_degradation': (max(relative_losses) if np.isfinite(max(relative_losses)) else None),
                                    'positive_loss_against_zero_baseline': any(not np.isfinite(x) for x in relative_losses),
                                    'checks': {k: bool(v) for k, v in checks.items()}}
    return {'synthetic_status': 'pass' if not invalid and all(r['status'] == 'pass' for r in backend_results.values()) else 'not_passed',
            'full_goal_complete': False,
            'real_error_audit': 'requires separately checked blinded adjudication evidence',
            'missing_cells': missing, 'duplicate_cells': repeated, 'invalid_records': invalid,
            'backends': backend_results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', nargs='+', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    result = aggregate([json.loads(path.read_text()) for path in args.results])
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(result['synthetic_status'])


if __name__ == '__main__':
    main()
