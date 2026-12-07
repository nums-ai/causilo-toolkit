"""Scientific acceptance checks using small measurement records, not model runs."""
from itertools import product
import unittest

from tfm_toolkit.tools.evaluation.label_error_detection.aggregate import (
    aggregate, BACKENDS, COMPARATORS, DATASETS, MECHANISMS, SEEDS,
)


def records(candidate=60, comparator=50):
    result = []
    for backend, dataset, mechanism, rate, seed in product(BACKENDS, DATASETS, MECHANISMS, (.05, .15), SEEDS):
        metadata = dict(backend=backend, dataset=dataset, mechanism=mechanism, nominal_rate=rate, seed=seed)
        metadata.update({k: 'fixture-only' for k in ('manifest_sha256', 'split_sha256', 'oof_cache_sha256',
                                                   'model_version', 'execution_mode', 'git_commit')})
        arms = {a: dict(errors_per_100_reviews=candidate if a == 'candidate' else comparator,
                        injected_error_ap=.5, review_coverage=.02, downstream_log_loss=1., pipeline_seconds=1., exact_recipe_verified=True)
                for a in ('candidate', *COMPARATORS)}
        result.append(dict(rows=1000, review_budget=20, metadata=metadata, arms=arms,
                           test_partition_unchanged=True, corruption_train_only=True, full_dataset_coverage=True,
                           noise_recipe_verified=True, cold_pipeline_timing_verified=True))
    return result


class AggregateTests(unittest.TestCase):
    def test_recovered_quality_with_incomplete_cold_timing_cannot_pass(self):
        for missing in (False, True):
            runs = records()
            runs[0]['cold_pipeline_timing_verified'] = False
            if missing:
                runs[0].pop('cold_pipeline_timing_verified')
            result = aggregate(runs)
            self.assertEqual(result['synthetic_status'], 'not_passed')
            self.assertEqual(result['backends']['causilo']['status'], 'incomplete')
            self.assertTrue(any(e['reason'] == 'original cold pipeline timing incomplete'
                                for e in result['backends']['causilo']['invalid_measurements']))

    def test_missing_coverage_is_incomplete(self):
        result = aggregate(records()[:-1])
        self.assertEqual(result['synthetic_status'], 'not_passed')
        self.assertEqual(len(result['missing_cells']), 1)
        self.assertFalse(result['full_goal_complete'])

    def test_strongest_fixed_comparator_and_audit_requirement(self):
        runs = records(candidate=54, comparator=40)
        for run in runs:
            run['arms']['aqua_simifeat']['errors_per_100_reviews'] = 50
        result = aggregate(runs)
        self.assertEqual(result['synthetic_status'], 'not_passed')
        for backend in result['backends'].values():
            self.assertEqual(backend['fixed_comparator'], 'aqua_simifeat')
            self.assertEqual(backend['mean_gain'], 4)
        result = aggregate(records())
        self.assertEqual(result['synthetic_status'], 'pass')
        self.assertFalse(result['full_goal_complete'])

    def test_single_cell_downstream_regression_fails(self):
        runs = records()
        runs[0]['arms']['candidate']['downstream_log_loss'] = 1.011
        result = aggregate(runs)
        self.assertFalse(result['backends']['causilo']['checks']['no_cell_loss_degradation_over_1pct'])
        self.assertEqual(result['synthetic_status'], 'not_passed')

    def test_duplicate_and_invalid_protocol_cells_fail(self):
        runs = records()
        result = aggregate(runs + [runs[0]])
        self.assertEqual(result['synthetic_status'], 'not_passed')
        self.assertEqual(len(result['duplicate_cells']), 1)
        runs[0]['metadata']['seed'] = 100
        result = aggregate(runs)
        self.assertEqual(len(result['invalid_records']), 1)
        self.assertEqual(len(result['missing_cells']), 1)


if __name__ == '__main__':
    unittest.main()
