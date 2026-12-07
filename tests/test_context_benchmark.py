import argparse
from contextlib import redirect_stdout
from io import StringIO
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from tfm_toolkit.tools.context.per_query_context_selection.gpu_benchmark import code_provenance, run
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


if __name__ == "__main__":
    unittest.main()
