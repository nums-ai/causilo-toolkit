"""Small evaluator integration; requires the optional pinned benchmark packages."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from tfm_toolkit.tools.evaluation.label_error_detection.benchmark import evaluate_cache


@unittest.skipUnless(importlib.util.find_spec('cleanlab') and importlib.util.find_spec('sklearn'),
                     'optional cleanlab/sklearn benchmark dependencies')
class BenchmarkTests(unittest.TestCase):
    def test_cache_comparators_use_observed_labels_and_shared_probabilities(self):
        payload = dict(row_ids=list('abcd'), classes=[0, 1], fold_ids=[0, 1, 0, 1],
                       probabilities=[[.95, .05], [.05, .95], [.05, .95], [.05, .95]],
                       observed_labels=[0, 0, 1, 1], original_labels=[0, 1, 1, 1])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'cache.json'
            path.write_text(json.dumps(payload))
            result = evaluate_cache(path, include_full_rankings=True)
        self.assertEqual(result['adoption_gate'], 'not_evaluated')
        self.assertEqual(result['rows'], 4)
        self.assertEqual(result['realized_flip_rate'], .25)
        for arm in result['arms'].values():
            self.assertEqual(arm['review_positions'][0], 1)
            self.assertEqual(set(arm['ranking_positions']), set(range(4)))
            self.assertEqual(arm['injected_error_ap'], 1)
            self.assertEqual(arm['errors_per_100_reviews'], 25)
