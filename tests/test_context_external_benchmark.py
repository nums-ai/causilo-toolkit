"""External-reference artifacts remain replayable and outside selector gates."""
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from tfm_toolkit.tools.context.per_query_context_selection import external_benchmark
from tfm_toolkit.tools.context.per_query_context_selection.rescore_pilot import rescore
from tfm_toolkit.tools.context.per_query_context_selection.portable_tabdpt import verify_official_timing


class ReferenceFixture:
    def __init__(self, checkpoint, **options):
        self.options = options
        self.requests = []

    def fit(self, X, y, task):
        self.fit_rows = len(X)
        self.classes = list(reversed(sorted(y.unique())))
        self.fit_metadata_ = {"fixture": True}
        return self

    def predict_proba(self, X, *, k):
        self.requests.append((k, len(X)))
        return pd.DataFrame(np.full((len(X), len(self.classes)), 1 / len(self.classes)),
                            index=X.index, columns=self.classes)

    def predict(self, X, *, k):
        self.requests.append((k, len(X)))
        return pd.Series(X.x0.to_numpy() ** 2 + X.x1.to_numpy(), index=X.index)


class ExternalBenchmarkTests(unittest.TestCase):
    def measure(self, task, directory, amortized_requests, *, queries=32, batches=2):
        args = SimpleNamespace(smoke=True, bundle=None, task=task, seed=42, pool_rows=64,
            queries=queries, target="target", output=str(Path(directory) / task),
            checkpoint="fixture.safetensors", checkpoint_sha256="a" * 64, device="cpu",
            k=256, compile=False, flash=False, batch32_batches=batches,
            amortized_requests=amortized_requests, code_revision=None)
        fixture = ReferenceFixture(args.checkpoint)
        with patch.object(external_benchmark, "version", return_value="fixture"):
            result = external_benchmark.run(args, provider_factory=lambda *a, **kw: fixture)
        return args, fixture, result

    def test_class_order_saved_cpu_replay_and_actual_requests(self):
        with tempfile.TemporaryDirectory() as directory:
            args, provider, result = self.measure("multiclass", directory, 1000)
            self.assertEqual(provider.fit_rows, 64)
            self.assertTrue(all(k == 256 for k, _ in provider.requests))
            self.assertEqual(set(result["results"]), {"external_tabdpt"})
            self.assertFalse(result["full_success_verified"])
            self.assertEqual(result["scope"], "external-reference-not-controlled-selector-gate")
            self.assertTrue(result["query_checks"]["batch_peer_independent"])
            self.assertTrue(result["query_checks"]["order_independent"])
            artifact = Path(args.output) / "predictions.csv"
            rows = pd.read_csv(artifact)
            self.assertEqual(json.loads(rows.classes.iloc[0]), [0, 1, 2])
            replay = rescore(artifact)["scores"]["external_tabdpt"]
            measured = result["results"]["external_tabdpt"]
            self.assertEqual(replay["queries"], 32)
            self.assertAlmostEqual(replay["error"], measured["error"])
            self.assertAlmostEqual(replay["p95_single_query_ms"], measured["p95_single_query_ms"])
            requests = pd.read_csv(Path(args.output) / "amortization-requests.csv")
            self.assertEqual(requests.request_position.tolist(), list(range(1000)))
            self.assertEqual(requests.query_position.tolist(), [i % 32 for i in range(1000)])

    def test_regression_replay_without_amortization(self):
        with tempfile.TemporaryDirectory() as directory:
            args, _, result = self.measure("regression", directory, 0)
            replay = rescore(Path(args.output) / "predictions.csv")["scores"]["external_tabdpt"]
            self.assertAlmostEqual(replay["error"], result["results"]["external_tabdpt"]["error"])
            self.assertFalse((Path(args.output) / "amortization-requests.csv").exists())

    def test_small_official_fold_timing_contract_preserves_quality_weight(self):
        with tempfile.TemporaryDirectory() as directory:
            args, _, result = self.measure("regression", directory, 1000, queries=17, batches=10)
            root = Path(args.output)
            verify_official_timing(root, 17)
            measured = result["results"]["external_tabdpt"]
            self.assertEqual(measured["requests"], 17)
            self.assertEqual(measured["timing_requests"], 30)
            replay = rescore(root / "predictions.csv")["scores"]["external_tabdpt"]
            self.assertEqual(replay["queries"], 17)
            self.assertAlmostEqual(replay["p95_single_query_ms"], measured["p95_single_query_ms"])
            requests = pd.read_csv(root / "amortization-requests.csv")
            requests.loc[999, "query_position"] = 16
            requests.to_csv(root / "amortization-requests.csv", index=False)
            with self.assertRaisesRegex(ValueError, "identity/latency"):
                verify_official_timing(root, 17)


if __name__ == "__main__":
    unittest.main()
