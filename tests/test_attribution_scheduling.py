"""Tiny deterministic schedule and fresh-binding contracts; no models or GPUs."""

import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from tfm_toolkit.backends.attribution import PreparedAttributionBackend
from tfm_toolkit.tools.interpretation.per_prediction_feature_attribution import tabarena_benchmark as runner
from tfm_toolkit.tools.interpretation.per_prediction_feature_attribution.journal import EventJournal, recover


class SchedulingTests(unittest.TestCase):
    def test_schedule_is_deterministic_and_each_round_contains_every_eligible_point(self):
        first = runner.request_schedule(6, [13, 14, 32, 120], 3, seed=42)
        self.assertEqual(first, runner.request_schedule(6, [13, 14, 32, 120], 3, seed=42))
        self.assertNotEqual(first["rounds"], runner.request_schedule(6, [13, 14, 32, 120], 3, seed=43)["rounds"])
        expected = {(method, budget) for method in ("permutation", "no_reuse", "shap", "shapiq")
                    for budget in (13, 14, 32, 120) if method not in ("permutation", "no_reuse") or budget >= 14}
        self.assertEqual({(point["method"], point["budget"]) for point in first["points"]}, expected)
        self.assertEqual(len(first["points"]), len(expected))
        for order in [first["warmup_order"], *first["rounds"]]:
            self.assertEqual(sorted(order), list(range(len(expected))))
        self.assertGreater(len({tuple(order) for order in first["rounds"]}), 1)
        self.assertEqual(first["version"], runner.SCHEDULE_VERSION)

    def run_stub(self, *, failure=None, journal_path=None):
        background, query = pd.DataFrame({"x": [0., 1.]}), pd.DataFrame({"x": [2.]})
        prepared = PreparedAttributionBackend("classification", background.columns,
            lambda frame: np.tile([.2, .8], (len(frame), 1)), classes=["no", "yes"],
            predict_label=lambda frame: ["yes"] * len(frame), native_batch_rows=4)
        bindings = []
        original = prepared.scalar_for
        def bind(frame):
            bindings.append(1)
            return original(frame)
        prepared.scalar_for = bind
        args = SimpleNamespace(output="unused.json", cache=None, backend="causilo",
            resolved_backend_options={"classification": {}}, queries=1, repeats=3, batch_size=3)
        payload = {"config": {"backend": "causilo", "queries": 1, "repeats": 3},
                   "scope": "pilot", "request_schedule": dict(runner.SCHEDULE_POLICY),
                   "coverage": [{"dataset": "tiny", "backend": "causilo", "status": "not_run", "queries_completed": 0}],
                   "queries": [], "records": [], "warmups": [], "method_failures": []}
        writer = EventJournal.create(journal_path, payload) if journal_path else None
        calls = []
        def method(scalar, donors, row, method, budget, cap, seed, *, expected_prediction):
            self.assertEqual((cap, expected_prediction), (3, .8))
            calls.append((method, budget, seed))
            scalar(row)
            if failure == (method, budget, seed):
                raise RuntimeError("scheduled point failed after endpoint")
            return np.array([0.]), .8, 1, 1, .001
        torch = SimpleNamespace(cuda=SimpleNamespace(reset_peak_memory_stats=lambda: None,
                                                     max_memory_allocated=lambda: 0))
        with patch.dict(sys.modules, {"torch": torch}), \
             patch.object(runner, "load_task", return_value=(background, pd.Series(["no", "yes"]), background, query, {})), \
             patch.object(runner, "prepare_attribution_backend", return_value=prepared), \
             patch.object(runner, "BUDGETS", ()), \
             patch.object(runner, "run_method", side_effect=method), patch.object(runner, "save"):
            runner.run_dataset({"dataset_name": "tiny", "problem_type": "binary"}, args, payload, journal=writer)
        return payload, prepared, calls, bindings

    def test_all_warmups_bind_fresh_then_rounds_preserve_seeds_and_native_costs(self):
        payload, prepared, calls, bindings = self.run_stub()
        schedule = payload["queries"][0]["request_schedule"]
        points = schedule["points"]
        self.assertEqual(len(points), 10)
        expected = [(points[index]["method"], points[index]["budget"], 42) for index in schedule["warmup_order"]]
        expected += [(points[index]["method"], points[index]["budget"], 42 + repeat)
                     for repeat, order in enumerate(schedule["rounds"]) for index in order]
        self.assertEqual(calls, expected)
        self.assertEqual(len(bindings), 1 + len(calls))  # Initial binding plus every fresh request.
        requests = payload["warmups"] + payload["records"]
        self.assertEqual([row["schedule_ordinal"] for row in requests], list(range(40)))
        self.assertEqual(len(payload["records"]), 30)
        for row in requests:
            self.assertEqual(row["binding_requests"], 2)
            self.assertEqual(row["binding_scored_rows"], 8)
            self.assertEqual((row["requests"], row["scored_rows"]), (3, 12))
            self.assertEqual((row["game_requests"], row["game_scored_rows"]), (1, 1))
            self.assertEqual(row["schedule_version"], runner.SCHEDULE_VERSION)
        for row in payload["records"]:
            self.assertEqual(row["seed"], 42 + row["repeat"])
        query = payload["queries"][0]
        costs = [query["initial_prediction_cost"], query["repeated_query_parity_cost"], query["oracle_cost"],
                 {"requests": query["game_parity"]["native_requests"],
                  "scored_rows": query["game_parity"]["native_scored_rows"]}, *requests]
        totals = payload["coverage"][0]["attribution_endpoint_totals"]
        for field in ("requests", "scored_rows"):
            self.assertEqual(totals[field], sum(cost[field] for cost in costs))
            self.assertEqual(totals[field], getattr(prepared, field))
        self.assertEqual(payload["coverage"][0]["status"], "completed")

    def test_timed_failure_retains_repeat_cost_and_journal_records_without_fabricated_remainder(self):
        with tempfile.TemporaryDirectory() as directory:
            journal = Path(directory) / "run.journal.jsonl"
            payload, prepared, calls, _ = self.run_stub(failure=("shap", 4, 43), journal_path=journal)
            recovered = recover(journal)
        failure = next(row for row in payload["method_failures"] if row.get("phase") == "timed")
        self.assertEqual((failure["method"], failure["budget"], failure["repeat"]), ("shap", 4, 1))
        self.assertEqual(failure["remaining_repeats_skipped"], [2])
        self.assertEqual((failure["requests"], failure["scored_rows"]), (3, 12))
        self.assertEqual(len(payload["records"]), 28)
        self.assertNotIn(("shap", 4, 44), calls)
        self.assertEqual(sum(row["method"] == "shap" and row["budget"] == 4 for row in payload["records"]), 1)
        self.assertEqual(recovered["records"], json.loads(json.dumps(payload["records"])))
        self.assertEqual(recovered["method_failures"], json.loads(json.dumps(payload["method_failures"])))
        self.assertEqual(recovered["coverage"][0]["status"], "completed_with_method_failures")
        self.assertEqual(recovered["coverage"][0]["attribution_endpoint_totals"]["requests"], prepared.requests)


if __name__ == "__main__":
    unittest.main()
