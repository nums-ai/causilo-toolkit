from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd

from tfm_toolkit.tools.context.per_query_context_selection.prepare_split import inner_plan
from tfm_toolkit.tools.context.per_query_context_selection.inner_validation import validate_folds


class SourcePlanTests(unittest.TestCase):
    def test_source_split_positions_and_independent_boundaries(self):
        roles = SimpleNamespace(group=("g",), unit="u", time=None,
                                to_dict=lambda: {"group": ["g"], "unit": "u", "time": None})
        calls = []
        def split(rows, **options):
            calls.append((list(rows), options))
            return np.array([0, 4]), np.array([1, 5])
        task = SimpleNamespace(regime="grouped", split_roles=roles, validation_split=split,
            container=SimpleNamespace(dataset=pd.DataFrame({"g": ["a", "b", "c", "d", "a", "b"],
                                                            "u": [0, 1, 2, 3, 0, 1]})))
        plan = inner_plan(task, SimpleNamespace(train=np.array([4, 0, 5, 1])))
        self.assertEqual(plan["folds"], [{"train": [1, 0], "validation": [3, 2]}])
        self.assertEqual(calls[0][1], {"fraction": .2, "random_state": 42})
        self.assertEqual(set(plan["boundary_groups"]), {"group", "unit"})

    def test_inner_row_target_uses_the_source_splitter_without_changing_outer_rows(self):
        roles = SimpleNamespace(group=(), unit=None, time=None, to_dict=lambda: {})
        rows = np.arange(10000)
        calls = []
        def split(source, *, fraction, random_state):
            calls.append((fraction, random_state))
            size = round(len(source) * fraction)
            return source[:-size], source[-size:]
        task = SimpleNamespace(regime="iid", split_roles=roles, validation_split=split,
                               container=SimpleNamespace(dataset=pd.DataFrame({"x": rows})))
        plan = inner_plan(task, SimpleNamespace(train=rows), max_validation_rows=1024)
        self.assertEqual(calls, [(.1024, 42)])
        self.assertEqual(len(plan["folds"][0]["validation"]), 1024)
        self.assertEqual(len(rows), 10000)
        self.assertEqual(plan["max_validation_rows_requested"], 1024)

    def test_missing_temporal_role_cannot_fall_back_to_random(self):
        task = SimpleNamespace(regime="temporal", split_roles=SimpleNamespace(time=None))
        with self.assertRaisesRegex(ValueError, "refusing random"):
            inner_plan(task, SimpleNamespace(train=np.arange(4)))

    def test_unused_missing_time_is_allowed_but_used_missing_time_is_not(self):
        validate_folds(4, [([0], [2])], regime="temporal", times=[0., 1., 2., np.nan])
        with self.assertRaisesRegex(ValueError, "non-missing timestamps"):
            validate_folds(4, [([0], [3])], regime="temporal", times=[0., 1., 2., np.nan])


if __name__ == "__main__":
    unittest.main()
