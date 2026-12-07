"""Tiny durable-file and stub-runner contracts; no SDKs, datasets or GPUs."""

from copy import deepcopy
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
from tfm_toolkit.tools.interpretation.per_prediction_feature_attribution import journal as log
from tfm_toolkit.tools.interpretation.per_prediction_feature_attribution import tabarena_benchmark as runner


def header():
    return {"config": {"backend": "causilo", "queries": 1, "repeats": 2},
            "source": {"commit": "a" * 40}, "request_id": "b" * 32,
            "scope": "pilot", "acceptance": "not_assessed",
            "coverage": [{"dataset": "tiny", "backend": "causilo", "status": "not_run", "queries_completed": 0}],
            "queries": [], "records": [], "warmups": [], "method_failures": []}


def evidence():
    start = {"dataset": "tiny", "backend": "causilo", "status": "started", "queries_completed": 0}
    fit = {**start, "model_setup_seconds": .2, "model": {"sha256": "verified-fixture"}}
    query = {"dataset": "tiny", "query": 0, "prediction": 2., "coalition_values": [.5, 2.],
             "oracle_values": [1.5], "reference_converged": True,
             "initial_prediction_cost": {"requests": 1, "scored_rows": 4, "elapsed_seconds": .01},
             "game_parity": {"passed": True, "native_requests": 2, "native_scored_rows": 8}}
    warmup = {"dataset": "tiny", "backend": "causilo", "query": 0, "method": "permutation", "budget": 4,
              "status": "completed", "requests": 1, "scored_rows": 4, "elapsed_ms": 2.}
    record = {"dataset": "tiny", "backend": "causilo", "query": 0, "repeat": 0,
              "method": "permutation", "budget": 4, "values": [1.5], "baseline": .5,
              "prediction": 2., "requests": 1, "scored_rows": 4, "elapsed_ms": 2.}
    return [("dataset_start", start), ("dataset_fit", fit), ("query", query),
            ("warmup", warmup), ("record", record)]


class JournalTests(unittest.TestCase):
    def create(self, directory, events=None):
        path = Path(directory) / "run.json.journal.jsonl"
        writer = log.EventJournal.create(path, header())
        for kind, data in evidence() if events is None else events:
            writer.append(kind, data)
        return path, writer

    def test_interruption_preserves_completed_requests_without_inventing_query_completion(self):
        with tempfile.TemporaryDirectory() as directory:
            path, writer = self.create(directory)
            recovered = log.recover(path)
        self.assertEqual(recovered["source"], header()["source"])
        self.assertEqual(recovered["request_id"], "b" * 32)
        self.assertEqual(recovered["coverage"][0]["status"], "interrupted")
        self.assertEqual(recovered["coverage"][0]["queries_completed"], 0)
        self.assertEqual(len(recovered["records"]), 1)
        self.assertEqual(len(recovered["queries"]), 1)
        self.assertEqual(recovered["queries"][0]["initial_prediction_cost"]["scored_rows"], 4)
        self.assertFalse(recovered["journal_recovery"]["run_closed"])

    def test_complete_status_costs_and_failures_are_preserved_only_when_journaled(self):
        with tempfile.TemporaryDirectory() as directory:
            path, writer = self.create(directory)
            writer.append("failure", {"dataset": "tiny", "query": 0, "method": "shap", "budget": 3,
                                      "reason": "stub baseline failure"})
            writer.append("query_complete", {"dataset": "tiny", "query": 0, "queries_completed": 1})
            writer.append("dataset_close", {"dataset": "tiny", "backend": "causilo",
                "status": "completed_with_method_failures", "queries_completed": 1,
                "attribution_endpoint_totals": {"requests": 8, "scored_rows": 32}})
            writer.append("run_complete", {})
            recovered = log.recover(path)
        self.assertTrue(recovered["journal_recovery"]["run_closed"])
        self.assertEqual(recovered["coverage"][0]["status"], "completed_with_method_failures")
        self.assertEqual(recovered["coverage"][0]["attribution_endpoint_totals"]["scored_rows"], 32)
        self.assertEqual(len(recovered["method_failures"]), 1)
        self.assertEqual(len(recovered["records"]), 1)  # Missing repeat1 is never fabricated.

    def test_only_truncated_final_line_is_tolerated(self):
        for tail in (b'{"kind":"rec', b'{"kind":"record","data":{"elapsed_ms":1e',
                     b'{"kind":"record","data":{"reason":"\\u0'):
            with tempfile.TemporaryDirectory() as directory:
                path, _ = self.create(directory)
                with path.open("ab") as stream:
                    stream.write(tail)
                recovered = log.recover(path)
                self.assertTrue(recovered["journal_recovery"]["truncated_tail_ignored"])
                self.assertEqual(len(recovered["records"]), 1)
        for tail in (b'{"kind": nonsense', b'{"bad":}\n', b'{"kind":"record","kind":"query"}'):
            with tempfile.TemporaryDirectory() as directory:
                path, writer = self.create(directory)
                with path.open("ab") as stream:
                    stream.write(tail)
                with self.assertRaises(ValueError):
                    log.recover(path)
        with tempfile.TemporaryDirectory() as directory:
            path, _ = self.create(directory)
            with path.open("ab") as stream:
                stream.write(b'{"broken":}\n{"kind":"run_complete","data":{}}\n')
            with self.assertRaisesRegex(ValueError, "Malformed"):
                log.recover(path)

    def test_duplicate_conflicting_and_orphan_events_are_rejected(self):
        cases = [evidence()[2], evidence()[3], evidence()[4], evidence()[0],
                 ("header", header()),
                 ("record", {**evidence()[4][1], "backend": "tabpfn"}),
                 ("record", {**evidence()[4][1], "repeat": 1, "prediction": 99.}),
                 ("record", {"dataset": "tiny", "query": 0, "repeat": 1, "method": "permutation", "budget": 4}),
                 ("dataset_close", {"dataset": "tiny", "status": "completed", "queries_completed": 1}),
                 ("dataset_fit", {**evidence()[1][1], "queries_completed": 1})]
        for extra in cases:
            with self.subTest(kind=extra[0]), tempfile.TemporaryDirectory() as directory:
                path, writer = self.create(directory)
                writer.append(*extra)
                with self.assertRaises(ValueError):
                    log.recover(path)
        with tempfile.TemporaryDirectory() as directory:
            path, _ = self.create(directory, [evidence()[0], evidence()[1], evidence()[4]])
            with self.assertRaisesRegex(ValueError, "saved query oracle"):
                log.recover(path)

    def test_cli_writes_only_new_output_and_writer_refuses_existing_or_deleted_journal(self):
        with tempfile.TemporaryDirectory() as directory:
            path, writer = self.create(directory)
            with self.assertRaises(FileExistsError):
                log.EventJournal.create(path, header())
            output = Path(directory) / "recovered.json"
            with patch.object(sys, "argv", ["recover", "--journal", str(path), "--output", str(output)]), patch("sys.stdout"):
                log.main()
            before = output.read_bytes()
            with patch.object(sys, "argv", ["recover", "--journal", str(path), "--output", str(output)]), patch("sys.stderr"):
                with self.assertRaises(SystemExit):
                    log.main()
            self.assertEqual(output.read_bytes(), before)
            path.unlink()
            with self.assertRaises(FileNotFoundError):
                writer.append("run_complete", {})

    def test_runner_journals_finished_timing_before_mid_query_termination_without_full_rewrite(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.json.journal.jsonl"
            payload = header()
            writer = log.EventJournal.create(path, payload)
            background, query = pd.DataFrame({"x": [0., 1.]}), pd.DataFrame({"x": [2.]})
            prepared = PreparedAttributionBackend("regression", background.columns, lambda frame: frame.x)
            args = SimpleNamespace(output="unused.json", cache=None, backend="causilo",
                resolved_backend_options={"regression": {}}, queries=1, repeats=2, batch_size=1)
            calls = []
            def method(scalar, *args, **kwargs):
                scalar(query)
                calls.append(1)
                if len(calls) == 12:  # Ten warmups, one completed timing, then interruption.
                    raise KeyboardInterrupt("deadline termination stub")
                return np.array([1.5]), .5, 1, 1, .001
            torch = SimpleNamespace(cuda=SimpleNamespace(reset_peak_memory_stats=lambda: None, max_memory_allocated=lambda: 0))
            with patch.dict(sys.modules, {"torch": torch}), \
                 patch.object(runner, "load_task", return_value=(background, pd.Series([0., 1.]), background, query, {})), \
                 patch.object(runner, "prepare_attribution_backend", return_value=prepared), \
                 patch.object(runner, "BUDGETS", ()), \
                 patch.object(runner, "run_method", side_effect=method), patch.object(runner, "save") as save:
                with self.assertRaises(KeyboardInterrupt):
                    runner.run_dataset({"dataset_name": "tiny", "problem_type": "regression"}, args, payload, journal=writer)
            self.assertEqual(save.call_count, 1)  # No full-payload rewrite for warmup/timing events.
            recovered = log.recover(path)
        self.assertEqual(recovered["coverage"][0]["status"], "interrupted")
        self.assertEqual(len(recovered["records"]), 1)
        self.assertEqual(len(recovered["warmups"]), 10)
        interrupted = [f for f in recovered["method_failures"] if f.get("phase") == "timed"]
        self.assertEqual(len(interrupted), 1)
        self.assertEqual(interrupted[0]["repeat"], 0)
        self.assertIn("KeyboardInterrupt", interrupted[0]["reason"])
        self.assertEqual(recovered["queries"][0]["coalition_values"], [.5, 2.])
        self.assertEqual(recovered["coverage"][0]["queries_completed"], 0)

    def test_completed_oracle_only_stub_replays_existing_json_payload_exactly(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "oracle.journal.jsonl"
            payload = header()
            payload["config"]["oracle_only"] = True
            payload["scope"] = "oracle_collection"
            writer = log.EventJournal.create(path, payload)
            background, query = pd.DataFrame({"x": [0., 1.]}), pd.DataFrame({"x": [2.]})
            prepared = PreparedAttributionBackend("regression", background.columns, lambda frame: frame.x)
            args = SimpleNamespace(output="unused.json", cache=None, backend="causilo", oracle_only=True,
                resolved_backend_options={"regression": {}}, queries=1, repeats=2, batch_size=1)
            torch = SimpleNamespace(cuda=SimpleNamespace(reset_peak_memory_stats=lambda: None, max_memory_allocated=lambda: 0))
            with patch.dict(sys.modules, {"torch": torch}), \
                 patch.object(runner, "load_task", return_value=(background, pd.Series([0., 1.]), background, query, {})), \
                 patch.object(runner, "prepare_attribution_backend", return_value=prepared), \
                 patch.object(runner, "save"), patch.object(runner, "run_method") as methods:
                runner.run_dataset({"dataset_name": "tiny", "problem_type": "regression"}, args, payload, journal=writer)
            methods.assert_not_called()
            writer.append("run_complete", {})
            recovered = log.recover(path)
            recovered.pop("journal_recovery")
            # JSON encodes tuple-valued metadata as arrays, as both real outputs do.
            self.assertEqual(recovered, json.loads(json.dumps(payload)))

    def test_main_refuses_existing_companion_journal_before_metadata_or_work(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "run.json"
            journal = Path(str(output) + ".journal.jsonl")
            journal.write_text("prior evidence")
            with patch.object(sys, "argv", ["runner", "--backend", "causilo", "--commit", "a" * 40,
                  "--output", str(output)]), patch.object(runner, "execution_identity") as receipt, patch("sys.stderr"):
                with self.assertRaises(SystemExit):
                    runner.main()
            receipt.assert_not_called()
            self.assertEqual(journal.read_text(), "prior evidence")


if __name__ == "__main__":
    unittest.main()
