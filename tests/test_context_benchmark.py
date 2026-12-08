import argparse
from contextlib import redirect_stdout
from io import StringIO
import importlib.util
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from tfm_toolkit.tools.context.per_query_context_selection.gpu_benchmark import code_provenance, run, load_split, make_native_fixed_backend
from tfm_toolkit.tools.context.per_query_context_selection.rescore_pilot import rescore


class FrequencyFixture:
    def prepare_proba(self, X, y):
        counts = y.value_counts(normalize=True).sort_index()
        return lambda queries: pd.DataFrame(np.tile(counts.to_numpy(), (len(queries), 1)),
                                           index=queries.index, columns=counts.index)


@unittest.skipUnless(importlib.util.find_spec("sklearn"), "Optional benchmark scikit-learn dependency")
class BenchmarkTests(unittest.TestCase):
    def test_packed_source_requires_explicit_revision_and_hashes_actual_files(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "src/tfm_toolkit/tools/context/per_query_context_selection/gpu_benchmark.py"
            source.parent.mkdir(parents=True)
            source.write_text("# source fixture\n")
            with patch("tfm_toolkit.tools.context.per_query_context_selection.gpu_benchmark.__file__", str(source)):
                with self.assertRaisesRegex(ValueError, "code-revision"):
                    code_provenance(SimpleNamespace(code_revision=None))
                state = code_provenance(SimpleNamespace(code_revision="a" * 40))
                self.assertEqual(state["git_commit"], "a" * 40)
                self.assertIsNone(state["git_dirty"])
                source.write_text("# changed fixture\n")
                changed = code_provenance(SimpleNamespace(code_revision="a" * 40))
                self.assertNotEqual(state["package_source_sha256"], changed["package_source_sha256"])

    def test_native_static_control_keeps_pinned_options_and_passes_sdk_cap(self):
        args = SimpleNamespace(backend="causilo", device="cuda", model_mode="light", seed=42,
                               checkpoint=None, reuse_model=True, k=1024)
        native = make_native_fixed_backend(args, classification=False)
        self.assertEqual(native.model_options["max_context"], 1024)
        self.assertEqual(native.model_options["mode"], "light")
        self.assertTrue(native.model_options["use_kv_cache"])
        args.backend = "demo"
        with self.assertRaisesRegex(ValueError, "Causilo-specific"):
            make_native_fixed_backend(args, classification=False)

    def test_source_bundle_restores_row_identity_and_categorical_values(self):
        from tfm_toolkit.tools.context.per_query_context_selection.feature_io import feature_schema, encode_features
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train = pd.DataFrame({"category": ["N/A", "", None], "number": [1., 2., 3.]})
            test = pd.DataFrame({"category": ["unseen", "N/A"], "number": [4., 5.]})
            schema = feature_schema(train)
            for name, frame in (("train", train), ("test", test)):
                encoded = encode_features(frame, schema)
                encoded["target"] = range(len(frame))
                encoded.to_csv(root / f"{name}.csv", index=False)
            ids = {"train": [30, 10, 20], "test": [50, 40]}
            metadata = {"dataset": "fixture", "revision": "fixture", "split_id": "fixture/0",
                        "partition": "iid", "license": "fixture", "feature_schema": schema}
            for name, rows in ids.items():
                metadata[f"{name}_positions"] = rows
                metadata[f"{name}_row_sha256"] = hashlib.sha256(np.array(rows, dtype="<i8").tobytes()).hexdigest()
            (root / "metadata.json").write_text(json.dumps(metadata))
            arguments = SimpleNamespace(smoke=False, bundle=directory, target="target")
            restored, query, _ = load_split(arguments)
            self.assertEqual(restored.index.tolist(), [30, 10, 20])
            self.assertEqual(query.index.tolist(), [50, 40])
            self.assertIsInstance(restored.category.dtype, pd.CategoricalDtype)
            self.assertEqual(query.category.tolist(), ["unseen", "N/A"])
            self.assertNotIn("unseen", restored.category.cat.categories)
            metadata["test_positions"] = [40, 50]
            (root / "metadata.json").write_text(json.dumps(metadata))
            with self.assertRaisesRegex(ValueError, "ordered hash"):
                load_split(arguments)

    def test_preflight_subset_is_explicit_and_never_a_complete_outer_partition(self):
        with tempfile.TemporaryDirectory() as directory:
            args = argparse.Namespace(smoke=True, bundle=None, backend="contract-fixture", device="cpu",
                task="binary", reuse_model=False, checkpoint=None, include_leaf=False, model_mode="light",
                seed=42, k=8, pool_rows=64, queries=32, target="target", output=str(Path(directory) / "subset"),
                preflight_query_limit=30, batch32_batches=1)
            with redirect_stdout(StringIO()):
                run(args, backend_override=FrequencyFixture())
            result = json.loads((Path(args.output) / "result.json").read_text())
            self.assertFalse(result["split"]["query_evaluation"]["complete_outer_partition"])
            self.assertEqual(result["split"]["query_evaluation"]["full_test_rows"], 32)
            self.assertEqual(result["results"]["mixed"]["requests"], 30)
            self.assertEqual(len(result["batch32_sampling"]["positions"][0]), 32)

    def test_classification_requests_replay_to_official_scores(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "binary-fixture"
            args = argparse.Namespace(smoke=True, bundle=None, backend="contract-fixture", device="cpu",
                task="binary", reuse_model=False, checkpoint=None, include_leaf=False, model_mode="light",
                seed=42, k=8, pool_rows=64, queries=32, target="target", output=str(output))
            with redirect_stdout(StringIO()):
                run(args, backend_override=FrequencyFixture())
            receipt = json.loads((output / "result.json").read_text())
            replay = rescore(output / "predictions.csv")
            self.assertEqual(receipt["scope"], "binary-pilot-not-Core2K-gate")
            for arm in ("global", "fixed", "numeric", "mixed", "matched_neighbor_knn"):
                self.assertAlmostEqual(receipt["results"][arm]["error"], replay["scores"][arm]["error"])
                self.assertEqual(replay["scores"][arm]["metric"], "1-auroc")
            self.assertGreater(receipt["results"]["matched_neighbor_knn"]["p95_single_query_ms"], 0)
            self.assertEqual(receipt["results"]["matched_neighbor_knn"]["requests"], 32)
            self.assertTrue(receipt["retrieval_checks"]["mixed"]["peer_and_order_independent"])

    def test_small_fold_quality_is_unique_and_timing_is_repeated_separately(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "small-fold"
            args = argparse.Namespace(smoke=True, bundle=None, backend="contract-fixture", device="cpu",
                task="binary", reuse_model=False, checkpoint=None, include_leaf=False, model_mode="light",
                seed=42, k=8, pool_rows=64, queries=17, target="target", output=str(output), batch32_batches=1)
            with redirect_stdout(StringIO()):
                run(args, backend_override=FrequencyFixture())
            receipt = json.loads((output / "result.json").read_text())
            replay = rescore(output / "predictions.csv")["scores"]
            quality = pd.read_csv(output / "predictions.csv")
            timing = pd.read_csv(output / "latency-requests.csv")
            for arm, measured in receipt["results"].items():
                if not isinstance(measured, dict):
                    continue
                self.assertEqual(measured["requests"], 17)
                self.assertEqual(measured["timing_requests"], 30)
                self.assertEqual(len(quality[quality.arm.eq(arm)]), 17)
                self.assertEqual(timing[timing.arm.eq(arm)].query_position.tolist(), [i % 17 for i in range(30)])
                self.assertAlmostEqual(replay[arm]["error"], measured["error"])
                self.assertAlmostEqual(replay[arm]["p95_single_query_ms"], measured["p95_single_query_ms"])
            # Truncated extra timings must not silently produce a new p95.
            timing.iloc[:-1].to_csv(output / "latency-requests.csv", index=False)
            with self.assertRaisesRegex(ValueError, "Timing artifact"):
                rescore(output / "predictions.csv")


if __name__ == "__main__":
    unittest.main()
